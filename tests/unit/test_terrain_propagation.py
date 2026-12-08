"""Terrain-particle forcing, state handoff and timing in openAMUNDSEN."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from openamundsen import modules, statevars
from rasterio.transform import from_origin

from openamundsen_da.core.forcing_persistence import StationaryForcing
from openamundsen_da.core.prior_forcing import build_prior_ensemble, validate_prior_forcing_manifest
from openamundsen_da.core.random_walk import ForcingWalk, WalkConfig
from openamundsen_da.core.runner import _dump_init_data, _resolve_state_file
from openamundsen_da.core.terrain_forcing import (
    PARAMETERS, TERMINAL_FORCING_FILENAME, TerrainForcingModel, read_unit_forcing,
    write_terminal_forcing, write_unit_forcing,
)
from openamundsen_da.io.paths import default_results_dir, meteo_dir_for_member, open_loop_dir, prior_root, state_pointer_path
from openamundsen_da.methods.pf.rejuvenate import rejuvenate, validate_rejuvenation_manifest
from openamundsen_da.methods.pf.resample import resample_from_weights
from openamundsen_da.methods.pf.terrain_analysis import analyze_terrain_event
from openamundsen_da.terrain_units import terrain_unit_paths
from openamundsen_da.util.restart_state import restore_terrain_restart
from openamundsen_da.util.runtime_generation import ensure_runtime_generation

GRID = np.array([[1, 2, 1], [2, 0, 0]], dtype=np.int32)
MEMBERS = ["member_001", "member_002"]


WALK = {
    "interval": "6h",
    "air_temperature": {"std_24h": 1.0}, "dew_point": {"std_24h": 0.1},
    "precipitation": {"std_24h": 0.2, "centering": "mean"},
    "shortwave": {"std_24h": 0.1, "centering": "median"},
}


PERSISTENCE = {"precipitation": {"decorrelation_hours": 24}}


def _setup(tmp: Path, local: bool, compact: bool = False, *, forcing_mode=None, region_id=None):
    setup = tmp / ("local" if local else "global")
    project = setup / "projects" / "demo"
    meteo = setup / "meteo"
    meteo.mkdir(parents=True)
    (setup / "domain.yml").write_text("timestep: h\n")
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
    if forcing_mode:
        config_path = project / "demo.yml"
        config = yaml.safe_load(config_path.read_text())
        config["data_assimilation"][forcing_mode] = WALK if forcing_mode == "random_walk" else PERSISTENCE
        if region_id is not None:
            config["data_assimilation"]["forcing_region_id"] = region_id
        config_path.write_text(yaml.safe_dump(config))
        (project / "steps/step_00/step_00.yml").write_text(
            "start_date: 2023-01-01 00:00:00\nend_date: 2023-01-01 12:00:00\n"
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


@pytest.mark.parametrize("local,resampled", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("forcing_mode", ["random_walk", "forcing_persistence"])
def test_evolving_forcing_inherits_terminal_forcing_with_parent_snow(tmp_path, local, resampled, forcing_mode):
    setup, first, second, _ = _setup(tmp_path, local, compact=True, forcing_mode=forcing_mode)
    units = [1, 2] if local else [1]
    origin = pd.Timestamp("2023-01-01")
    checkpoint = pd.Timestamp("2023-01-01 12:00")
    da = yaml.safe_load((first.parent.parent / "demo.yml").read_text())["data_assimilation"]

    def trajectory(member, start, rows):
        values = list(rows.values())
        if forcing_mode == "forcing_persistence":
            return StationaryForcing(da, 10, member, origin, "12h", values, checkpoint=start)
        return ForcingWalk(WalkConfig.parse(WALK, "12h"), 10, member, origin, start, values)

    terminal = {}
    open_loop = open_loop_dir(first)
    for i, member in enumerate(["open_loop", *MEMBERS]):
        root = prior_root(first) / member
        _dump_init_data(_model_state(i), default_results_dir(root) / "model_state.pickle.gz")
        if member == "open_loop":
            continue
        initial = read_unit_forcing(root, units)
        assert (meteo_dir_for_member(root) / "A.csv").read_bytes() == (
            meteo_dir_for_member(open_loop) / "A.csv"
        ).read_bytes()
        walk = trajectory(member, origin, initial)
        terminal[member] = dict(zip(units, walk.at(checkpoint), strict=True))
        write_terminal_forcing(root, units, checkpoint, walk)
        assert not np.array_equal(terminal[member][1], initial[1])
        if forcing_mode == "forcing_persistence":
            np.testing.assert_array_equal(terminal[member][1][[0, 2, 3]], np.array(initial[1])[[0, 2, 3]])

    if local:
        # Only unit 1 selects parent 1 twice. Unit 2 carries both parents.
        evidence = pd.DataFrame([
            (u, m, u == 1, "accepted" if u == 1 else "masked", [0.0, -100.0][i] if u == 1 else np.nan)
            for u in units for i, m in enumerate(MEMBERS)
        ], columns=["unit_id", "member_id", "accepted", "reason", "log_likelihood"])
        analyze_terrain_event(
            step_dir=first, previous_step_dir=None, unit_ids=units, member_ids=MEMBERS,
            evidence=evidence, event_key="fsca", seed=15, ess_threshold=1.5,
        )
    else:
        weights = first / "assim/weights_hs_20230101.csv"
        pd.DataFrame({"member_id": MEMBERS, "weight": [1., 0.] if resampled else [.5, .5]}).to_csv(weights, index=False)
        summary = resample_from_weights(
            step_dir=first, source_ensemble="prior", target_ensemble="posterior",
            weights_csv=weights, seed=15, algorithm="systematic",
            ess_threshold=1.5, ess_threshold_ratio=None, overwrite=False,
        )
        assert summary["resampled"] is resampled

    kwargs = dict(setup_dir=setup, prev_step_dir=first, next_step_dir=second)
    rejuvenate(**kwargs)
    manifest = validate_rejuvenation_manifest(**kwargs)
    assert manifest["propagation_method"] == forcing_mode
    assert sum(row["path"].endswith(TERMINAL_FORCING_FILENAME) for row in manifest["input_inventory"]) == 2

    next_at = {}
    for member in MEMBERS:
        child = prior_root(second) / member
        corrections = read_unit_forcing(child, units)
        parents = {u: MEMBERS[0] if u == 1 and resampled else member for u in units}
        for u, parent in parents.items():
            np.testing.assert_array_equal(corrections[u], terminal[parent][u])

        pointer = state_pointer_path(child)
        state_file = _resolve_state_file(default_results_dir(child))
        if local:
            model = _model_state(0)
            restore_terrain_restart(model, GRID, pointer, state_file)
            for u, parent in parents.items():
                expected = _model_state(MEMBERS.index(parent) + 1).state.snow.ice
                np.testing.assert_array_equal(model.state.snow.ice[:, GRID == u], expected[:, GRID == u])
        else:
            assert state_file == default_results_dir(prior_root(first) / parents[1]) / "model_state.pickle.gz"
        assert (meteo_dir_for_member(child) / "A.csv").read_bytes() == (
            meteo_dir_for_member(open_loop_dir(second)) / "A.csv"
        ).read_bytes()
        continuation = trajectory(member, checkpoint, corrections)
        next_at[member] = continuation.at(pd.Timestamp("2023-01-02"))[0]

    assert not np.array_equal(next_at[MEMBERS[0]], next_at[MEMBERS[1]])
    if resampled and not local:
        pointer = state_pointer_path(first / "ensembles" / "posterior" / MEMBERS[1])
        original = pointer.read_bytes()
        wrong = default_results_dir(prior_root(first) / MEMBERS[1]) / "model_state.pickle.gz"
        pointer.write_text(json.dumps({"path": str(wrong)}))
        with pytest.raises(RuntimeError, match="input_inventory_sha256"):
            validate_rejuvenation_manifest(**kwargs)
        with pytest.raises(ValueError, match="snow checkpoint differs"):
            rejuvenate(**kwargs)
        pointer.write_bytes(original)
    (prior_root(first) / MEMBERS[0] / TERMINAL_FORCING_FILENAME).unlink()
    with pytest.raises(RuntimeError, match="input_inventory_sha256"):
        validate_rejuvenation_manifest(**kwargs)


@pytest.mark.parametrize("forcing_mode", ["random_walk", "forcing_persistence"])
def test_evolving_forcing_initial_draws_use_region_identity(tmp_path, forcing_mode):
    def draws(directory, region):
        return _setup(tmp_path / directory, False, forcing_mode=forcing_mode, region_id=region)[-1]

    north = draws("first", "north")
    assert north == draws("replay", "north")
    assert north != draws("south", "south")
    assert north != draws("none", None)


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
