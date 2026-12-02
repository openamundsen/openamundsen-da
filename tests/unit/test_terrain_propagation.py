"""Terrain-particle forcing, state handoff and timing in openAMUNDSEN."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
from openamundsen import modules, statevars
from rasterio.transform import from_origin

from openamundsen_da.core.prior_forcing import build_prior_ensemble, validate_prior_forcing_manifest
from openamundsen_da.core.runner import _dump_init_data, _resolve_state_file
from openamundsen_da.core.terrain_forcing import PARAMETERS, TerrainForcingModel, read_unit_forcing, write_unit_forcing
from openamundsen_da.io.paths import default_results_dir, meteo_dir_for_member, open_loop_dir, prior_root, state_pointer_path
from openamundsen_da.methods.pf.rejuvenate import rejuvenate, validate_rejuvenation_manifest
from openamundsen_da.methods.pf.terrain_analysis import analyze_terrain_event
from openamundsen_da.terrain_units import terrain_unit_paths
from openamundsen_da.util.restart_state import restore_terrain_restart
from openamundsen_da.util.runtime_generation import ensure_runtime_generation

GRID = np.array([[1, 2, 1], [2, 0, 0]], dtype=np.int32)
MEMBERS = ["member_001", "member_002"]


def _setup(tmp: Path, local: bool, compact: bool = False):
    setup = tmp / ("local" if local else "global")
    project = setup / "projects" / "demo"
    meteo = setup / "meteo"
    meteo.mkdir(parents=True)
    (meteo / "stations.csv").write_text("id,name,x,y,alt\nA,Station A,100,100,2000\n")
    (meteo / "A.csv").write_text(
        "date,temp,rel_hum,precip,sw_in\n2023-01-01,273.15,75,1,100\n2023-01-02,273.15,75,1,100\n"
    )
    for n in (0, 1):
        step = project / "steps" / f"step_0{n}"
        step.mkdir(parents=True)
        (step / f"step_0{n}.yml").write_text(f"start_date: 2023-01-0{n+1}\nend_date: 2023-01-0{n+1}\n")
    mode = "semi_distributed" if local else "domain_wide"
    (project / "demo.yml").write_text(
        f"data_assimilation:\n  spatial_mode: {mode}\n"
        "  prior_forcing: {ensemble_size: 2, random_seed: 10, sigma_t: 2, sigma_rh: 1, "
        "sigma_p: 0.1, mu_p: 0.1, sigma_sw: 0.05}\n"
    )
    if local:
        raster, _ = terrain_unit_paths(project)
        raster.parent.mkdir(parents=True)
        with rasterio.open(
            raster, "w", driver="GTiff", width=3, height=2, count=1, dtype="int32",
            nodata=0, transform=from_origin(100, 100, 10, 10),
        ) as writer:
            writer.write(GRID, 1)
    if compact:
        ensure_runtime_generation(project)
    first = project / "steps/step_00"
    build_prior_ensemble(meteo, project, first, max_workers=1)
    draws = validate_prior_forcing_manifest(input_meteo_dir=meteo, project_dir=project, step_dir=first)["members"]
    return setup, first, project / "steps/step_01", draws


def _model_state(parent_number):
    state = statevars.StateVariableManager(*GRID.shape)
    snow = state.add_category("snow")
    snow.add_variable("layers", dtype=int)
    snow.add_variable("ice", dim3=3)
    state.initialize()
    for name in snow._meta:
        var = snow[name]
        var[...] = np.arange(var.size).reshape(var.shape) + 100 * parent_number
    return SimpleNamespace(state=state)


@pytest.mark.parametrize("compact", [False, True])
def test_two_window_terrain_ancestry_preserves_full_layers_and_forcing(tmp_path, compact):
    setup, first, second, draws = _setup(tmp_path, local=True, compact=compact)
    _, _, _, global_draws = _setup(tmp_path, local=False)
    assert draws == global_draws
    for i, member in enumerate(["open_loop", *MEMBERS]):
        root = prior_root(first) / member
        _dump_init_data(_model_state(i), default_results_dir(root) / "model_state.pickle.gz")
        if member != "open_loop":
            station_path = meteo_dir_for_member(root) / "A.csv"
            base_path = meteo_dir_for_member(open_loop_dir(first)) / "A.csv"
            assert station_path.read_bytes() == base_path.read_bytes()
            row = tuple(draws[i-1][k] for k in PARAMETERS)
            assert read_unit_forcing(root, [1, 2]) == {1: row, 2: row}

    # Unit 1 selects parent 1 twice, unit 2 keeps its original particles.
    evidence = pd.DataFrame([
        (u, m, u == 1, "accepted" if u == 1 else "masked", [0.0, -100.0][i] if u == 1 else np.nan)
        for u in (1, 2) for i, m in enumerate(MEMBERS)
    ], columns=["unit_id", "member_id", "accepted", "reason", "log_likelihood"])
    analyze_terrain_event(
        step_dir=first, previous_step_dir=None, unit_ids=[1, 2], member_ids=MEMBERS,
        evidence=evidence, event_key="fsca", seed=15, ess_threshold=1.5,
    )
    kwargs = dict(setup_dir=setup, prev_step_dir=first, next_step_dir=second)
    rejuvenate(**kwargs)
    validate_rejuvenation_manifest(**kwargs)
    child = prior_root(second) / MEMBERS[1]
    pointer = state_pointer_path(child)
    state_file = _resolve_state_file(default_results_dir(child))
    model = _model_state(0)
    restore_terrain_restart(model, GRID, pointer, state_file)
    for name in model.state.snow._meta:
        base = _model_state(2).state.snow[name]
        expected = np.where(GRID == 1, _model_state(1).state.snow[name], base)
        np.testing.assert_array_equal(model.state.snow[name], expected)
        assert model.state.snow[name].dtype == base.dtype
    row_a, row_b = [tuple(row[k] for k in PARAMETERS) for row in draws]
    assert read_unit_forcing(child, [1, 2]) == {1: row_a, 2: row_b}
    assert (meteo_dir_for_member(child) / "A.csv").read_bytes() == (
        meteo_dir_for_member(open_loop_dir(second)) / "A.csv"
    ).read_bytes()
    write_unit_forcing(child, {1: row_b, 2: row_a})
    with pytest.raises(RuntimeError, match="output_inventory_sha256"):
        validate_rejuvenation_manifest(**kwargs)


def test_gridded_corrections_precede_phase_and_longwave(tmp_path, monkeypatch):
    model = TerrainForcingModel.__new__(TerrainForcingModel)
    model.grid = SimpleNamespace(roi=GRID > 0, center_lon=0, center_lat=0)
    model._require_interpolation = True
    model._require_canopy = model._require_evapotranspiration = False
    model.config = SimpleNamespace(
        snow=SimpleNamespace(model="multilayer"), soil=SimpleNamespace(thickness=[0.1]),
        meteo=SimpleNamespace(precipitation_phase=SimpleNamespace(method="temp", threshold_temp=273.15, temp_range=0, enforce_no_snow_below_rain=False)),
        timezone=0,
    )
    model.state = statevars.StateVariableManager(*GRID.shape)
    statevars.add_default_state_variables(model)
    model.state.initialize()
    model.state.base.dem[:] = 2000
    member = tmp_path / "member_001"
    write_unit_forcing(member, {1: (-3.0, 2.0, -2.0, 0.5), 2: (3.0, 0.5, 1.0, 1.5)})
    model.set_unit_forcing(GRID, member)
    met = model.state.meteo
    met.temp[:] = 273.15
    met.rel_hum[:] = 80
    met.precip[:] = 2
    model._process_meteo_data()
    np.testing.assert_allclose(met.snowfall[GRID == 1], 4)
    np.testing.assert_allclose(met.rainfall[GRID == 2], 1)
    np.testing.assert_allclose(met.precip[GRID == 0], 2)
    assert np.all(met.rel_hum[GRID == 1] > 80)
    assert np.all(met.rel_hum[GRID == 2] < 80)

    radiation = modules.radiation
    model.date = pd.Timestamp("2023-01-01")
    model._simulation_timezone_shift = pd.Timedelta(0)
    monkeypatch.setattr(radiation, "sun_parameters", lambda *args: {})
    monkeypatch.setattr(radiation, "clear_sky_shortwave_irradiance", lambda model: None)
    monkeypatch.setattr(radiation, "shortwave_irradiance", lambda model: model.state.meteo.sw_in.fill(100))
    observed = []
    monkeypatch.setattr(radiation, "longwave_irradiance", lambda model: observed.append(model.state.meteo.sw_in.copy()))
    model._irradiance()
    np.testing.assert_equal(observed[0], np.select([GRID == 1, GRID == 2], [50, 150], default=100))
