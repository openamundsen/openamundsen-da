from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from openamundsen_da.util.verification_times import (
    matched_verification_times,
    verification_consumers,
    verification_windows,
)

SETUP = {
    "timestep": "3h",
    "timezone": 1,
    "output_data": {"grids": {"format": "netcdf", "variables": [
        {"name": "snowdepth_instantaneous", "var": "snow.depth"},
    ]}},
}


def project(*times):
    return {"start_date": "2021-05-01", "end_date": "2021-06-30 21:00",
            "data_assimilation": {"output": {"verification": {"snow_presence_probability": {"times": list(times)}}}}}


def step(root, name, start, end):
    path = root / name
    path.mkdir()
    (path / "step.yml").write_text(f"start_date: '{start}'\nend_date: '{end}'\n")
    return path


def test_matches_seconds_offsets_and_groups_by_the_model_instant(tmp_path):
    cfg = SimpleNamespace(
        project=project("2021-05-31T12:15:59.024+02:00", "2021-05-31T10:20:00Z", "2021-06-25T10:16:01Z"),
        setup=SETUP,
    )
    before = step(tmp_path, "before", "2021-05-01 00:00", "2021-05-31 21:00")
    final = step(tmp_path, "final", "2021-06-01 00:00", "2021-06-30 21:00")
    grouped = verification_windows(cfg, [before, final])
    assert grouped == {
        before: {datetime(2021, 5, 31, 12): (datetime(2021, 5, 31, 10, 15, 59, 24000, tzinfo=timezone.utc),
                                              datetime(2021, 5, 31, 10, 20, tzinfo=timezone.utc))},
        final: {datetime(2021, 6, 25, 12): (datetime(2021, 6, 25, 10, 16, 1, tzinfo=timezone.utc),)},
    }


@pytest.mark.parametrize(("times", "message"), [
    (["2021-05-31"], "timezone"),
    (["2021-05-31T09:30:00Z"], "tied"),
    (["2021-04-30T22:59:59Z"], "outside"),
    (["2021-06-30T20:00:01Z"], "outside"),
    (["2021-05-31T11:00:00Z", "2021-05-31T12:00:00+01:00"], "Duplicate"),
])
def test_invalid_requests(times, message):
    with pytest.raises(ValueError, match=message):
        matched_verification_times(project(*times), SETUP)


def test_empty_disabled_requires_no_clock_or_windows(tmp_path):
    assert not verification_consumers(tmp_path)
    assert not verification_windows(SimpleNamespace(project=project()), [])
    assert not matched_verification_times({"data_assimilation": {}}, {})


@pytest.mark.parametrize("error", ["overlap", "gap", "output"])
def test_uses_actual_window_and_instantaneous_output_schedule(tmp_path, error):
    cfg = SimpleNamespace(project=project("2021-05-31T10:15:59Z"), setup=SETUP)
    owner = step(tmp_path, "before", "2021-05-01 00:00", "2021-05-31 21:00")
    if error == "overlap":
        windows = [owner, step(tmp_path, "other", "2021-05-31 00:00", "2021-06-30 21:00")]
    elif error == "gap":
        windows = [step(tmp_path, "after", "2021-06-01 00:00", "2021-06-30 21:00")]
    else:
        with (owner / "step.yml").open("a") as f:
            f.write("output_data:\n  grids:\n    format: netcdf\n    variables:\n"
                    "      - {name: snowdepth_instantaneous, var: snow.depth, freq: D}\n")
        windows = [owner]
    with pytest.raises(ValueError, match="output schedule|exactly one propagation window"):
        verification_windows(cfg, windows)


def test_canonical_project_path_and_time_inventory_are_stable(tmp_path: Path):
    root = tmp_path / "alpine"
    folder = root / "projects" / "winter"
    folder.mkdir(parents=True)
    (root / "alpine.yml").write_text("timestep: 3h\ntimezone: 1\n")
    import yaml

    (folder / "winter.yml").write_text(yaml.safe_dump(project("2021-05-31T10:15Z", "2021-05-31T11:01Z")))
    assert verification_consumers(folder) == (
        folder / "results/verification/snow_presence_probability/20210531T120000.nc",
    )


def test_pbs_matches_enabled_output_and_allows_omission():
    cfg = project("2021-05-31T10:00:00Z")
    cfg["data_assimilation"]["method"] = "particle_batch_smoother"
    assert matched_verification_times(cfg, SETUP) == {
        datetime(2021, 5, 31, 12): (datetime(2021, 5, 31, 10, tzinfo=timezone.utc),),
    }
    cfg["data_assimilation"]["output"] = {}
    assert matched_verification_times(cfg, {}) == {}


def test_submicrosecond_acquisition_is_never_silently_truncated():
    with pytest.raises(ValueError, match="microsecond precision"):
        matched_verification_times(project("2021-05-31T10:00:00.000000001Z"), SETUP)


def test_propagation_captures_requested_grid_when_a_completed_member_is_reused(tmp_path, monkeypatch):
    """The final propagation window can have skipped member launches and no observation update."""
    from openamundsen_da.benchmark import verification_probability
    from openamundsen_da.pipeline import project as pipeline

    root = tmp_path / "alpine"
    folder = root / "projects" / "winter"
    (folder / "steps").mkdir(parents=True)
    (root / "meteo").mkdir()
    final = step(folder / "steps", "step_00_init", "2021-05-01 00:00", "2021-06-30 21:00")
    member = final / "ensembles/prior/member_001"
    member.mkdir(parents=True)
    run = pipeline.OrchestratorConfig(
        setup_dir=root, project_dir=folder, storage_admission_client=SimpleNamespace(leaf_id="winter"),
        initial_step_preadmitted=True,
    )
    config = SimpleNamespace(
        project=project("2021-06-25T10:16:01Z"), setup=SETUP, setup_dir=root, project_dir=folder,
    )
    monkeypatch.setattr(pipeline, "load_project_configuration", lambda _: config)
    monkeypatch.setattr(pipeline, "load_assimilation_events", lambda _: [])
    monkeypatch.setattr(pipeline, "output_retention_mode", lambda _: "full")
    monkeypatch.setattr(pipeline, "validate_assimilation_requirements", lambda **kw: None)
    monkeypatch.setattr(pipeline, "_setup_logger", lambda *args: None)
    monkeypatch.setattr(pipeline, "build_prior_ensemble", lambda **kw: {"completed_step": final.name, "materialized_bytes": {}})
    monkeypatch.setattr(pipeline, "ensure_setup_roi_grid", lambda _: root / "roi.asc")
    monkeypatch.setattr(pipeline, "_find_roi", lambda _: root / "roi.gpkg")
    monkeypatch.setattr(pipeline, "resolve_landcover_mask", lambda *args: SimpleNamespace(enabled=False))
    calls = []

    def successful_resume(**kwargs):
        calls.append(("propagate", kwargs["step_dir"]))
        return {"summary": {"failed": 0, "skipped": 1}}

    class Captured(Exception):
        pass

    def capture(**kwargs):
        calls.append(("capture", kwargs["step_dir"]))
        assert kwargs["model_time"] == datetime(2021, 6, 25, 12)
        assert kwargs["observation_times"] == (datetime(2021, 6, 25, 10, 16, 1, tzinfo=timezone.utc),)
        raise Captured

    monkeypatch.setattr(pipeline, "launch_members", successful_resume)
    monkeypatch.setattr(verification_probability, "write_verification_probability", capture)
    with pytest.raises(Captured):
        pipeline._run_project_impl(run, run_start=datetime(2021, 5, 1))
    assert calls == [("propagate", final), ("capture", final)]


def test_wet_schedule_and_consumers_are_independent_from_optical(tmp_path):
    import yaml
    from openamundsen_da.util.verification_times import project_verification_windows

    folder = tmp_path / "alpine/projects/winter"
    folder.mkdir(parents=True)
    setup = dict(SETUP)
    variables = [*SETUP["output_data"]["grids"]["variables"],
                 {"name": "liquid_water_content_instantaneous", "var": "snow.liquid_water_content"}]
    setup["output_data"] = {"grids": {"format": "netcdf", "variables": variables}}
    cfg = project("2021-05-31T10:15Z")
    cfg["data_assimilation"]["output"]["verification"]["wet_snow_probability"] = {"times": ["2021-06-02T10:16Z"]}
    (folder / "winter.yml").write_text(yaml.safe_dump(cfg))
    (folder.parent.parent / "alpine.yml").write_text(yaml.safe_dump(setup))
    assert verification_consumers(folder) == (
        folder / "results/verification/snow_presence_probability/20210531T120000.nc",
        folder / "results/verification/wet_snow_probability/20210602T120000.nc",
    )
    owner = step(folder, "step_00_init", "2021-05-01 00:00", "2021-06-30 21:00")
    config = SimpleNamespace(project=cfg, setup=setup)
    grouped = project_verification_windows(config, [owner])
    assert list(grouped[owner]["wet_snow_probability"]) == [datetime(2021, 6, 2, 12)]
    variables[1]["freq"] = "D"
    with pytest.raises(ValueError, match="liquid_water_content_instantaneous.*outside its output schedule"):
        project_verification_windows(config, [owner])
