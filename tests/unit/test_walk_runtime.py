"""Forcing evolution at the station and grid hooks and member checkpoint boundary."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from openamundsen.model import OpenAmundsen

from openamundsen_da.core import runner
from openamundsen_da.core.forcing_persistence import StationaryForcing
from openamundsen_da.core.random_walk import ForcingWalk, WalkConfig
from openamundsen_da.core.terrain_forcing import (
    TERMINAL_FORCING_FILENAME,
    StationWalkModel,
    TerrainForcingModel,
    read_terminal_forcing,
    write_unit_forcing,
)
from openamundsen_da.util.humidity import perturb_relative_humidity_via_dew_point


DATES = pd.date_range("2023-01-01", periods=4, freq="6h")
BLOCK = {
    "interval": "model",
    "air_temperature": {"std_24h": 1},
    "dew_point": {"std_24h": 0.3},
    "precipitation": {"std_24h": 0.2, "centering": "mean"},
    "shortwave": {"std_24h": 0.1, "centering": "median"},
}
INITIAL = np.array([[1.0, 0.8, -0.5, 1.2]])


def _walk(initial=INITIAL):
    return ForcingWalk(WalkConfig.parse(BLOCK, "6h"), 2, "member_001", DATES[0], DATES[0], initial)


def test_domain_walk_at_model_times_before_station_interpolation(monkeypatch):
    dims = ("station", "time")
    stations = xr.Dataset({
        "temp": (dims, np.full((2, 4), 271.0)),
        "rel_hum": (dims, np.full((2, 4), 80.0)),
        "precip": (dims, [[1.0, 2, 0, np.nan], [3, 0, 4, 5]]),
        "sw_in": (dims, [[0.0, 10, 30, 0], [0, 20, np.nan, 0]]),
    }, coords={"station": ["A", "B"], "time": DATES})
    baseline = stations.copy(deep=True)
    model = StationWalkModel.__new__(StationWalkModel)
    model._walk = _walk()
    model.dates = DATES
    monkeypatch.setattr(OpenAmundsen, "_read_meteo_data", lambda self: stations)
    corrected = model._read_meteo_data()
    reference = _walk()
    for i, date in enumerate(DATES):
        delta_t, f_p, delta_td, f_sw = reference.at(date)[0]
        native = baseline.isel(time=i)
        actual = corrected.isel(time=i)
        np.testing.assert_allclose(actual.temp, native.temp + delta_t)
        np.testing.assert_allclose(actual.rel_hum, perturb_relative_humidity_via_dew_point(
            native.temp, native.rel_hum, delta_td, delta_t=delta_t,
        ))
        np.testing.assert_allclose(actual.precip, native.precip * f_p)
        np.testing.assert_allclose(actual.sw_in, native.sw_in * f_sw)


def test_terrain_walk_updates_unit_corrections_at_each_model_time(tmp_path, monkeypatch):
    model = TerrainForcingModel.__new__(TerrainForcingModel)
    grid = np.array([[0, 10], [10, 20]])
    model.grid = SimpleNamespace(roi=grid > 0)
    model._require_interpolation = True
    initial = np.vstack([INITIAL, [-3.0, 1.8, 2.5, 0.8]])
    model.set_unit_forcing(grid, tmp_path, _walk(initial))
    reference = _walk(initial)
    monkeypatch.setattr(OpenAmundsen, "_process_meteo_data", lambda self: None)
    for date in DATES:
        model.date = date
        model.state = SimpleNamespace(meteo=SimpleNamespace(
            temp=np.full(grid.shape, 273.0), rel_hum=np.full(grid.shape, 80.0), precip=np.ones(grid.shape),
        ))
        model._process_meteo_data()
        for unit, values in zip([10, 20], reference.at(date), strict=True):
            np.testing.assert_allclose(model.state.meteo.temp[grid == unit], 273.0 + values[0])
            np.testing.assert_allclose(model.state.meteo.precip[grid == unit], values[1])
        assert model.state.meteo.temp[0, 0] == 273.0


@pytest.mark.parametrize("forcing_mode", ["random_walk", "forcing_persistence"])
def test_member_resume_requires_matching_forcing_and_successful_final_time(tmp_path, monkeypatch, forcing_mode):
    setup = tmp_path / "alpine"
    project = setup / "projects" / "demo"
    step = project / "steps" / "step_00_init"
    member = step / "ensembles/prior/member_001"
    member.mkdir(parents=True)
    (setup / "alpine.yml").write_text("timestep: 6h\n")
    da = {
        "prior_forcing": {"random_seed": 2, "sigma_t": 1, "mu_p": 0.1, "sigma_p": 0.2, "sigma_rh": 1, "sigma_sw": 0.1},
        forcing_mode: BLOCK if forcing_mode == "random_walk" else {"precipitation": {"decorrelation_hours": 24}},
    }
    (project / "demo.yml").write_text(json.dumps({
        "start_date": DATES[0].isoformat(),
        "data_assimilation": da,
    }))
    (step / "00.yml").write_text(f"start_date: '{DATES[0]}'\nend_date: '{DATES[-1]}'\n")
    write_unit_forcing(member, {1: tuple(INITIAL[0])})
    monkeypatch.chdir(tmp_path)
    cfg = SimpleNamespace(start_date=DATES[0], end_date=DATES[-1], timestep="6h")
    monkeypatch.setattr(runner, "load_merged_config", lambda *a, **k: cfg)
    def save_state(model, filename, **kwargs):
        filename.write_bytes(b"valid snow state")
        return True

    monkeypatch.setattr(runner, "_save_state_dump", save_state)

    class SimulatedModel:
        def __init__(self, config, walk):
            self.walk = walk
            self.dates = pd.date_range(config.start_date, config.end_date, freq=config.timestep)

        def initialize(self):
            pass

        def run(self):
            for self.date in self.dates:
                self.walk.at(self.date)

    monkeypatch.setattr(runner, "StationWalkModel", SimulatedModel)
    args = (project, setup, step, member)
    terminal = member / TERMINAL_FORCING_FILENAME
    assert runner.run_member(*args).status == "success"
    original = terminal.read_bytes()
    expected = (_walk() if forcing_mode == "random_walk"
                else StationaryForcing(da, 2, member.name, DATES[0], "6h", INITIAL))
    np.testing.assert_array_equal(read_terminal_forcing(member, [1], DATES[-1])[1], expected.at(DATES[-1])[0])
    with pytest.raises(ValueError, match="time differs"):
        read_terminal_forcing(member, [1], DATES[0])
    assert runner.run_member(*args).status == "skipped"
    state = member / "results/model_state.pickle.gz"

    # Run the first model tick of the next analysis window under identity ancestry.
    next_date = DATES[-1] + pd.Timedelta("6h")
    next_step = project / "steps/step_01"
    child = next_step / "ensembles/prior" / member.name
    child.mkdir(parents=True)
    (next_step / "01.yml").write_text(f"start_date: '{next_date}'\nend_date: '{next_date}'\n")
    (child / "state_pointer.json").write_text(json.dumps({"path": str(state)}))
    write_unit_forcing(child, read_terminal_forcing(member, [1], DATES[-1]))
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_copy_state_vars_from_init_file", lambda *args: None)
        next_cfg = SimpleNamespace(start_date=next_date, end_date=next_date, timestep="6h")
        patch.setattr(runner, "load_merged_config", lambda *args, **kwargs: next_cfg)
        assert runner.run_member(project, setup, next_step, child).status == "success"
    np.testing.assert_array_equal(read_terminal_forcing(child, [1], next_date)[1], expected.at(next_date)[0])

    state.write_bytes(b"different snow state")
    assert runner.run_member(*args).status == "success"
    assert state.read_bytes() == b"valid snow state"
    state.unlink()
    monkeypatch.setattr(runner, "completed_retention_paths", lambda p: {state.relative_to(p).as_posix()})
    assert runner.run_member(*args).status == "skipped"
    terminal.write_text("{}")
    assert runner.run_member(*args).status == "success"
    assert terminal.read_bytes() == original
    terminal.unlink()
    assert runner.run_member(*args).status == "success"
    assert terminal.read_bytes() == original
    monkeypatch.setattr(SimulatedModel, "run", lambda self: setattr(self, "date", DATES[0]))
    failed = runner.run_member(*args, overwrite=True)
    assert failed.status == "failed" and "did not reach" in failed.error
    assert not terminal.exists()


def test_member_reuse_checks_warm_pointer_and_each_selected_snow_checkpoint(tmp_path):
    project = tmp_path / "projects/demo"
    step = project / "steps/step_01"
    step.mkdir(parents=True)
    source_a = project / "steps/parent_a.gz"
    source_b = project / "steps/parent_b.gz"
    source_a.write_bytes(b"first snow state")
    source_b.write_bytes(b"second snow state")
    pointer = step / "state_pointer.json"
    ancestry = {"path": "../parent_a.gz", "unit_checkpoints": {"1": "../parent_a.gz", "2": "../parent_b.gz"}}
    pointer.write_text(json.dumps(ancestry))
    checkpoint = step / TERMINAL_FORCING_FILENAME
    checkpoint.write_bytes(b"unchanged corrections")
    forcing_files = {checkpoint.name: checkpoint}
    manifest = step / "member_run.json"
    snow = runner._snow_checkpoint_hashes(project, tmp_path, step, [pointer, source_a, source_a, source_b])
    assert len(snow) == 3
    manifest.write_text(json.dumps({
        "status": "success", "walk_sha256": {checkpoint.name: runner.sha256_file(checkpoint)}, "snow_sha256": snow,
    }))
    assert runner._is_successful_run(manifest, forcing_files, project)
    pointer.write_text(json.dumps({**ancestry, "path": "../parent_b.gz"}))
    assert not runner._is_successful_run(manifest, forcing_files, project)
    pointer.write_text(json.dumps(ancestry))
    source_b.write_bytes(b"changed snow state")
    assert not runner._is_successful_run(manifest, forcing_files, project)
