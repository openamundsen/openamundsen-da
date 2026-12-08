from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from openamundsen_da import clean_project, prepare_project, render_project, run_project
from openamundsen_da.exceptions import (
    LowDiskPauseError,
    ObservationPreprocessingError,
    ProjectCleanupError,
    ProjectPreparationError,
    ProjectRunError,
)
from openamundsen_da.manifests import (
    file_inventory,
    inventory_digest,
    load_manifest,
    workflow_manifest_path,
    write_manifest_atomic,
)
from openamundsen_da.observations import preprocess_snow_cover
from openamundsen_da.results import ObservationProduct, RenderResult, WorkflowStatus


@pytest.fixture(autouse=True)
def _stub_storage_preadmission(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep public API unit tests focused outside dedicated admission tests."""
    monkeypatch.setattr(
        "openamundsen_da.pipeline.project.preadmit_project_storage",
        lambda config: config,
    )


def _write_public_project(tmp_path: Path) -> Path:
    setup_dir = tmp_path / "alpine"
    project_dir = setup_dir / "projects" / "winter"
    project_dir.mkdir(parents=True)
    (setup_dir / "alpine.yml").write_text(
        """
input_data:
  grids:
    dir: grids
  meteo:
    dir: meteo
output_data:
  grids:
    format: netcdf
domain: alpine
resolution: 100
""".lstrip(),
        encoding="utf-8",
    )
    (project_dir / "winter.yml").write_text(
        """
run_mode: single
start_date: '2022-10-01'
end_date: '2023-06-30'
obs:
  stations:
    dir: obs/stations
  snowcover:
    dir: obs/snowcover
    format: geotiff
    product_tag: SNOWCOVER
    summary_csv: obs/summaries/winter/scf_summary.csv
    classes:
      valid: [0, 1]
      cloud: [2]
      water: [3]
      nodata: [255]
data_assimilation:
  prior_forcing:
    ensemble_size: 3
    random_seed: 11
    sigma_t: 0.5
    mu_p: 0.0
    sigma_p: 0.2
    sigma_rh: 0.3
    sigma_sw: 0.05
  resampling:
    algorithm: systematic
    ess_threshold_ratio: 0.7
    seed: 12
  rejuvenation:
    seed: 13
  likelihood:
    scf:
      obs_sigma: 0.1
      use_binomial: false
      sigma_floor: 0.05
      sigma_cloud_scale: 0.1
      min_sigma: 0.03
      min_support_coverage_ratio: 0.0
  uncertainty:
    scf:
      enabled: true
      input_dir: obs/snowcover
      ingest: {scf_variable: fsc}
      assimilation: {sigma_mode: formula}
  output:
    grids:
      format: netcdf
  assimilation_events:
    - date: '2023-04-26'
      variable: scf
      product: SNOWCOVER
""".lstrip(),
        encoding="utf-8",
    )
    (setup_dir / "obs" / "stations").mkdir(parents=True)
    (setup_dir / "obs" / "snowcover").mkdir(parents=True)
    summary = setup_dir / "obs" / "summaries" / "winter" / "scf_summary.csv"
    summary.parent.mkdir(parents=True)
    summary.write_text("date,scf,source\n2023-04-26,0.5,snow.tif\n", encoding="utf-8")
    return project_dir


def test_all_six_public_operations_are_available_from_top_level() -> None:
    import openamundsen_da

    assert callable(openamundsen_da.preprocess_snow_cover)
    assert callable(openamundsen_da.preprocess_wet_snow)
    assert callable(openamundsen_da.prepare_project)
    assert callable(openamundsen_da.run_project)
    assert callable(openamundsen_da.render_project)
    assert callable(openamundsen_da.clean_project)


def test_prepare_project_returns_frozen_result_and_reuses_matching_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)

    def fake_skeleton(_setup_dir: Path, target: Path, *, overwrite: bool) -> None:
        step = target / "steps" / "step_00_init"
        step.mkdir(parents=True, exist_ok=True)
        (step / "00.yml").write_text(
            "start_date: '2022-10-01'\nend_date: '2023-04-26'\n",
            encoding="utf-8",
        )

    def fake_observations(target: Path, _summary: Path, *, product: str, overwrite: bool) -> None:
        obs = target / "steps" / "step_00_init" / "obs" / "obs_scf_SNOWCOVER_20230426.csv"
        obs.parent.mkdir(parents=True, exist_ok=True)
        obs.write_text("date,scf\n2023-04-26,0.5\n", encoding="utf-8")

    monkeypatch.setattr("openamundsen_da.api.create_project_skeleton", fake_skeleton)
    monkeypatch.setattr("openamundsen_da.api.prepare_scf_observations", fake_observations)

    completed = prepare_project(project_dir)
    reused = prepare_project(project_dir)

    assert completed.status is WorkflowStatus.COMPLETED
    assert reused.status is WorkflowStatus.REUSED
    assert completed.observation_paths == reused.observation_paths
    with pytest.raises(FrozenInstanceError):
        completed.status = WorkflowStatus.REUSED  # type: ignore[misc]


def test_prepare_project_refuses_mismatched_reuse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)

    def fake_skeleton(_setup_dir: Path, target: Path, *, overwrite: bool) -> None:
        step = target / "steps" / "step_00_init"
        step.mkdir(parents=True, exist_ok=True)
        (step / "00.yml").write_text("start_date: '2022-10-01'\n", encoding="utf-8")

    monkeypatch.setattr("openamundsen_da.api.create_project_skeleton", fake_skeleton)
    monkeypatch.setattr("openamundsen_da.api.prepare_scf_observations", lambda *args, **kwargs: None)
    prepare_project(project_dir)
    summary = project_dir.parent.parent / "obs" / "summaries" / "winter" / "scf_summary.csv"
    summary.write_text("date,scf,source\n2023-04-26,0.9,changed.tif\n", encoding="utf-8")

    with pytest.raises(ProjectPreparationError, match="inputs differ"):
        prepare_project(project_dir)


def test_prepare_project_overwrite_removes_stale_step_directories(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    stale = project_dir / "steps" / "step_99_stale" / "stale.txt"
    stale.parent.mkdir(parents=True)
    stale.write_text("stale\n", encoding="utf-8")

    def fake_skeleton(_setup_dir: Path, target: Path, *, overwrite: bool) -> None:
        assert overwrite is True
        step = target / "steps" / "step_00_init"
        step.mkdir(parents=True)
        (step / "00.yml").write_text("start_date: '2022-10-01'\n", encoding="utf-8")

    monkeypatch.setattr("openamundsen_da.api.create_project_skeleton", fake_skeleton)
    monkeypatch.setattr("openamundsen_da.api.prepare_scf_observations", lambda *args, **kwargs: None)

    prepare_project(project_dir, overwrite=True)

    assert not stale.exists()
    assert (project_dir / "steps" / "step_00_init" / "00.yml").is_file()


def test_prepare_project_does_not_overwrite_completed_run(tmp_path: Path) -> None:
    project_dir = _write_public_project(tmp_path)
    run_manifest = project_dir / "results" / "run_manifest.json"
    write_manifest_atomic(run_manifest, {"operation": "run-project", "status": "success"})

    with pytest.raises(ProjectPreparationError, match="immutable"):
        prepare_project(project_dir, overwrite=True)


def test_single_domain_operations_reject_subdomain_projects(tmp_path: Path) -> None:
    project_dir = _write_public_project(tmp_path)
    project_yaml = project_dir / "winter.yml"
    project_yaml.write_text(
        project_yaml.read_text(encoding="utf-8").replace("run_mode: single", "run_mode: subdomain"),
        encoding="utf-8",
    )

    with pytest.raises(ProjectPreparationError, match="subdomains command tree"):
        prepare_project(project_dir)
    with pytest.raises(ProjectRunError, match="subdomains command tree"):
        run_project(project_dir)
    with pytest.raises(ProjectCleanupError, match="after merge"):
        clean_project(project_dir)
    with pytest.raises(ObservationPreprocessingError, match="subdomains command tree"):
        preprocess_snow_cover(project_dir)


def test_preprocess_snow_cover_returns_typed_result_and_reuses_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    setup_dir = project_dir.parent.parent
    raster = setup_dir / "obs" / "snowcover" / "snow.tif"
    raster.write_bytes(b"raster")
    roi = setup_dir / "env" / "roi.gpkg"
    roi.parent.mkdir()
    roi.write_bytes(b"roi")
    summary = setup_dir / "obs" / "summaries" / "winter" / "scf_summary.csv"
    summary.unlink()

    monkeypatch.setattr("openamundsen_da.observations.ensure_setup_roi_vector", lambda _setup: roi)

    def fake_summarize(**kwargs) -> list[Path]:
        target = kwargs["output_root"] / kwargs["project_label"] / "scf_summary.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("date,scf,source\n2023-04-26,0.5,snow.tif\n", encoding="utf-8")
        return [raster]

    monkeypatch.setattr("openamundsen_da.observations.summarize_snowcover_directory", fake_summarize)

    completed = preprocess_snow_cover(project_dir)
    reused = preprocess_snow_cover(project_dir)

    assert completed.product is ObservationProduct.SNOW_COVER
    assert completed.status is WorkflowStatus.COMPLETED
    assert completed.processed_count == 1
    assert reused.status is WorkflowStatus.REUSED


def test_render_project_returns_deterministically_ordered_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    results = project_dir / "results"

    def fake_plots(**_kwargs) -> list[str]:
        for name in ("z.png", "a.png"):
            path = results / "plots" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"plot")
        return ["plots"]

    def fake_maps(**_kwargs) -> list[Path]:
        path = results / "maps" / "map.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"map")
        return [path]

    def fake_report(**_kwargs) -> Path:
        path = results / "reports" / "project_report.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"pdf")
        return path

    monkeypatch.setattr("openamundsen_da.pipeline.rendering.render_project_plots", fake_plots)
    monkeypatch.setattr("openamundsen_da.pipeline.rendering.project_maps_enabled", lambda _project: True)
    monkeypatch.setattr("openamundsen_da.pipeline.rendering.render_project_maps", fake_maps)
    monkeypatch.setattr("openamundsen_da.pipeline.rendering.build_project_collection_pdf", fake_report)

    result = render_project(project_dir, max_workers=2)

    assert [path.name for path in result.plot_paths] == ["a.png", "z.png"]
    assert [path.name for path in result.map_paths] == ["map.png"]
    assert [path.name for path in result.report_paths] == ["project_report.pdf"]


def _mark_prepared(project_dir: Path) -> None:
    step = project_dir / "steps" / "step_00_init"
    step.mkdir(parents=True, exist_ok=True)
    (step / "00.yml").write_text(
        "start_date: '2022-10-01'\nend_date: '2023-06-30'\n",
        encoding="utf-8",
    )
    setup_dir = project_dir.parent.parent
    outputs = file_inventory(root=setup_dir, files=[step / "00.yml"])
    write_manifest_atomic(
        workflow_manifest_path(project_dir, "preparation"),
        {
            "operation": "prepare-project",
            "preparation_schema_version": 2,
            "status": "success",
            "outputs": outputs,
            "output_digest": inventory_digest(outputs),
        },
    )


def _fake_successful_execution(project_dir: Path) -> RenderResult:
    results = project_dir / "results"
    compact = results / "grids" / "da_output_grids.nc"
    benchmark = results / "benchmark" / "manifest.json"
    plot = results / "plots" / "overview.png"
    report = results / "reports" / "project_report.pdf"
    perf_csv = results / "plots" / "perf" / "project_perf_metrics.csv"
    perf_plot = results / "plots" / "perf" / "project_perf.png"
    for path, content in (
        (compact, b"netcdf"),
        (benchmark, b'{"status": "success"}\n'),
        (plot, b"plot"),
        (report, b"pdf"),
        (perf_csv, b"time,cpu\n"),
        (perf_plot, b"perf"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    member_results = (
        project_dir
        / "steps"
        / "step_00_init"
        / "ensembles"
        / "prior"
        / "member_001"
        / "results"
    )
    member_results.mkdir(parents=True, exist_ok=True)
    (member_results / "member_run.json").write_text(
        '{"member": "member_001", "status": "success"}\n', encoding="utf-8"
    )
    (member_results / "model_state.pickle.gz").write_bytes(b"state")
    (member_results.parent / "state_pointer.json").write_text(
        '{"path": "results/model_state.pickle.gz"}\n',
        encoding="utf-8",
    )
    return RenderResult(
        project_dir=project_dir.resolve(),
        status=WorkflowStatus.COMPLETED,
        plot_paths=(plot.resolve(),),
        map_paths=(),
        report_paths=(report.resolve(),),
    )


def test_run_project_low_disk_preflight_writes_no_runtime_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    _mark_prepared(project_dir)
    monkeypatch.setattr(
        "openamundsen_da.pipeline.project.preadmit_project_storage",
        lambda _config: (_ for _ in ()).throw(LowDiskPauseError("80% preflight")),
    )
    monkeypatch.setattr(
        "openamundsen_da.pipeline.project.start_perf_monitor",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("performance monitor started before admission")
        ),
    )

    with pytest.raises(LowDiskPauseError, match="80%"):
        run_project(project_dir)

    assert not (project_dir / "results").exists()
    assert not list(project_dir.glob("*.log"))


def test_run_project_finalizes_manifest_then_cleans_restart_states(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    _mark_prepared(project_dir)
    calls = 0
    lifecycle: list[str] = []

    def fake_execute(_config) -> RenderResult:
        nonlocal calls
        calls += 1
        return _fake_successful_execution(project_dir)

    monkeypatch.setattr("openamundsen_da.pipeline.project.run_project", fake_execute)

    state = (
        project_dir
        / "steps"
        / "step_00_init"
        / "ensembles"
        / "prior"
        / "member_001"
        / "results"
        / "model_state.pickle.gz"
    )

    def fake_snapshot(_config) -> bool:
        assert not state.exists()
        lifecycle.append("post-cleanup-snapshot")
        return True

    def fake_report(*, project_dir: Path, output: Path) -> Path:
        lifecycle.append("report-refresh")
        output.write_bytes(b"refreshed-pdf")
        return output

    monkeypatch.setattr("openamundsen_da.api.capture_perf_snapshot", fake_snapshot)
    monkeypatch.setattr("openamundsen_da.api.build_project_collection_pdf", fake_report)

    completed = run_project(project_dir, max_workers=2)
    reused = run_project(project_dir, max_workers=2)

    manifest = load_manifest(completed.manifest_path)
    assert calls == 1
    assert completed.status is WorkflowStatus.COMPLETED
    assert reused.status is WorkflowStatus.REUSED
    assert not state.exists()
    assert manifest is not None
    assert manifest["status"] == "success"
    assert manifest["stages"] == {"execution": "success", "render": "success", "cleanup": "success"}
    assert manifest["cleanup"]["deleted_count"] == 2
    assert lifecycle == ["post-cleanup-snapshot", "report-refresh"]
    assert (project_dir / "results" / "reports" / "project_report.pdf").read_bytes() == b"refreshed-pdf"


def test_open_loop_reference_reuse_binds_science_after_report_refresh(tmp_path, monkeypatch):
    import yaml

    project = _write_public_project(tmp_path)
    path = project / "winter.yml"
    setup_path = project.parent.parent / "alpine.yml"
    setup = yaml.safe_load(setup_path.read_text())
    setup["timestep"] = "3h"
    setup_path.write_text(yaml.safe_dump(setup))
    cfg = yaml.safe_load(path.read_text())
    da = cfg["data_assimilation"]
    da["method"] = "ensemble_open_loop"
    for key in ("assimilation_events", "resampling", "rejuvenation", "benchmark"):
        da.pop(key, None)
    path.write_text(yaml.safe_dump(cfg))
    prepare_project(project)

    def simulate(_config):
        result = _fake_successful_execution(project)
        step = project / "steps/step_00_init/assim"
        step.mkdir(exist_ok=True)
        for name in ("prior_weights.csv", "prior_weights_manifest.json", "prior_forcing_manifest.json"):
            (step / name).write_text("fixture")
        return result

    monkeypatch.setattr("openamundsen_da.pipeline.project.run_project", simulate)
    monkeypatch.setattr("openamundsen_da.api.capture_perf_snapshot", lambda cfg: False)
    result = run_project(project)
    result.render_result.report_paths[0].write_bytes(b"refreshed presentation")
    assert run_project(project).status is WorkflowStatus.REUSED
    result.compact_output_path.write_bytes(b"edited scientific output")
    with pytest.raises(ProjectRunError, match="outputs no longer match"):
        run_project(project)


@pytest.mark.parametrize("forcing_mode", ["random_walk", "forcing_persistence"])
def test_evolving_run_binds_forcing_checkpoints_and_requires_them_before_cleanup(tmp_path, monkeypatch, forcing_mode):
    project = _write_public_project(tmp_path)
    config = project / "winter.yml"
    forcing = """  random_walk:
    interval: model
    air_temperature: {std_24h: 0.1}
    dew_point: {std_24h: 0}
    precipitation: {std_24h: 0}
    shortwave: {std_24h: 0}
"""
    if forcing_mode == "forcing_persistence":
        forcing = "  forcing_persistence: {precipitation: {decorrelation_hours: 24}}\n"
    config.write_text(config.read_text().replace("ensemble_size: 3", "ensemble_size: 1").replace(
        "  prior_forcing:", forcing + "  prior_forcing:",
    ))
    _mark_prepared(project)
    member = project / "steps/step_00_init/ensembles/prior/member_001"
    terminal = member / "terminal_forcing.json"

    def fake_execute(_config):
        result = _fake_successful_execution(project)
        write_manifest_atomic(member / "terrain_forcing.json", {"member": member.name})
        return result

    monkeypatch.setattr("openamundsen_da.pipeline.project.run_project", fake_execute)
    with pytest.raises(ProjectRunError, match="Missing required forcing correction.*terminal_forcing"):
        run_project(project)
    assert (member / "results/model_state.pickle.gz").is_file()
    write_manifest_atomic(terminal, {"member": member.name})
    run_project(project)
    assert run_project(project).status is WorkflowStatus.REUSED
    terminal.unlink()
    with pytest.raises(ProjectRunError, match="outputs no longer match"):
        run_project(project)


def test_run_project_refuses_success_when_post_cleanup_ledger_is_invalid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    _mark_prepared(project_dir)
    monkeypatch.setattr(
        "openamundsen_da.pipeline.project.run_project",
        lambda _config: _fake_successful_execution(project_dir),
    )
    import openamundsen_da.api as api_mod

    real_cleanup = api_mod.clean_project_artifacts

    def corrupt_after_cleanup(project: Path, *, apply: bool):
        result = real_cleanup(project, apply=apply)
        ledger_path = project / "results" / "retention_manifest.json"
        ledger = load_manifest(ledger_path)
        assert ledger is not None
        ledger["generations"][-1]["identity_sha256"] = "corrupt"
        write_manifest_atomic(ledger_path, ledger)
        return result

    monkeypatch.setattr(api_mod, "clean_project_artifacts", corrupt_after_cleanup)

    with pytest.raises(ProjectRunError, match="generation 1 identity changed"):
        run_project(project_dir)

    manifest = load_manifest(project_dir / "results" / "run_manifest.json")
    assert manifest is not None
    assert manifest["status"] == "failed"
    assert manifest["stages"]["cleanup"] == "failed"


def test_completed_run_reuse_ignores_generated_roi_and_later_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    _mark_prepared(project_dir)
    calls = 0

    def fake_execute(_config) -> RenderResult:
        nonlocal calls
        calls += 1
        return _fake_successful_execution(project_dir)

    monkeypatch.setattr("openamundsen_da.pipeline.project.run_project", fake_execute)
    run_project(project_dir)

    setup_dir = project_dir.parent.parent
    grids = setup_dir / "grids"
    grids.mkdir(parents=True, exist_ok=True)
    (grids / "roi_alpine_100.asc").write_bytes(b"generated-roi")
    (grids / "roi_alpine_100.prj").write_bytes(b"generated-crs")
    later_manifest = project_dir / ".openamundsen-da" / "manifests" / "render-diagnostics.json"
    write_manifest_atomic(later_manifest, {"operation": "render-diagnostics", "status": "success"})
    extra_plot = project_dir / "results" / "plots" / "later_diagnostic.png"
    extra_plot.write_bytes(b"diagnostic")

    reused = run_project(project_dir)

    assert reused.status is WorkflowStatus.REUSED
    assert calls == 1


def test_run_project_rejects_changed_preparation_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    _mark_prepared(project_dir)
    monkeypatch.setattr(
        "openamundsen_da.pipeline.project.run_project",
        lambda _config: (_ for _ in ()).throw(RuntimeError("interrupted")),
    )
    with pytest.raises(ProjectRunError, match="interrupted"):
        run_project(project_dir)

    step_yaml = project_dir / "steps" / "step_00_init" / "00.yml"
    step_yaml.write_text("start_date: '2022-11-01'\nend_date: '2023-06-30'\n", encoding="utf-8")

    with pytest.raises(ProjectRunError, match="Preparation outputs differ"):
        run_project(project_dir)


def test_run_project_retains_restart_states_when_required_output_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    _mark_prepared(project_dir)

    def fake_execute(_config) -> RenderResult:
        result = _fake_successful_execution(project_dir)
        result.report_paths[0].unlink()
        return result

    monkeypatch.setattr("openamundsen_da.pipeline.project.run_project", fake_execute)
    snapshot_calls: list[Path] = []
    monkeypatch.setattr(
        "openamundsen_da.api.capture_perf_snapshot",
        lambda config: snapshot_calls.append(config.project_dir) or True,
    )

    with pytest.raises(Exception, match="report validation"):
        run_project(project_dir)

    state = (
        project_dir
        / "steps"
        / "step_00_init"
        / "ensembles"
        / "prior"
        / "member_001"
        / "results"
        / "model_state.pickle.gz"
    )
    manifest = load_manifest(project_dir / "results" / "run_manifest.json")
    assert state.is_file()
    assert manifest is not None
    assert manifest["status"] == "failed"
    assert manifest["stages"]["execution"] == "failed"
    assert manifest["stages"]["cleanup"] == "pending"
    assert snapshot_calls == []


def test_run_project_rejects_mismatched_resume_before_manifest_write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    _mark_prepared(project_dir)

    def fake_failure(_config):
        raise RuntimeError("interrupted")

    monkeypatch.setattr("openamundsen_da.pipeline.project.run_project", fake_failure)
    with pytest.raises(Exception, match="interrupted"):
        run_project(project_dir)
    manifest_path = project_dir / "results" / "run_manifest.json"
    summary = project_dir.parent.parent / "obs" / "summaries" / "winter" / "scf_summary.csv"
    summary.write_text("date,scf,source\n2023-04-26,0.8,changed.tif\n", encoding="utf-8")
    before = manifest_path.read_bytes()

    with pytest.raises(Exception, match="inputs differ"):
        run_project(project_dir)

    assert manifest_path.read_bytes() == before


def test_run_project_records_interruption_and_retains_restart_states(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    _mark_prepared(project_dir)

    def fake_interrupt(_config) -> None:
        state = (
            project_dir
            / "steps"
            / "step_00_init"
            / "ensembles"
            / "prior"
            / "member_001"
            / "results"
            / "model_state.pickle.gz"
        )
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_bytes(b"restart")
        raise KeyboardInterrupt

    monkeypatch.setattr("openamundsen_da.pipeline.project.run_project", fake_interrupt)

    with pytest.raises(KeyboardInterrupt):
        run_project(project_dir)

    manifest = load_manifest(project_dir / "results" / "run_manifest.json")
    assert manifest is not None
    assert manifest["status"] == "interrupted"
    assert manifest["stages"]["execution"] == "interrupted"
    assert manifest["stages"]["cleanup"] == "pending"
    assert (
        project_dir
        / "steps"
        / "step_00_init"
        / "ensembles"
        / "prior"
        / "member_001"
        / "results"
        / "model_state.pickle.gz"
    ).is_file()


def test_run_project_resumes_failed_matching_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_dir = _write_public_project(tmp_path)
    _mark_prepared(project_dir)

    monkeypatch.setattr(
        "openamundsen_da.pipeline.project.run_project",
        lambda _config: (_ for _ in ()).throw(RuntimeError("first attempt failed")),
    )
    with pytest.raises(ProjectRunError, match="first attempt failed"):
        run_project(project_dir)

    monkeypatch.setattr(
        "openamundsen_da.pipeline.project.run_project",
        lambda _config: _fake_successful_execution(project_dir),
    )
    resumed = run_project(project_dir)
    manifest = load_manifest(resumed.manifest_path)

    assert resumed.status is WorkflowStatus.COMPLETED
    assert manifest is not None
    assert manifest["status"] == "success"
    assert manifest["resumed_from_status"] == "failed"


def test_terrain_preparation_tracks_membership_inputs_and_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    project = _write_public_project(tmp_path)
    setup = project.parent.parent
    project_yaml = project / "winter.yml"
    original = project_yaml.read_text()
    project_yaml.write_text(original.replace("data_assimilation:\n", (
        "data_assimilation:\n  terrain_units: {elevation_band_m: 200, aspect_sectors: 4, slope_classes: true}\n"
    )))
    with (setup / "alpine.yml").open("a") as file:
        file.write("crs: EPSG:25832\ntimestep: 3h\n")
    grids = setup / "grids"
    grids.mkdir()
    dem = grids / "dem_alpine_100.tif"
    roi = np.ones((4, 4), dtype=np.uint8)
    roi[0, 0] = 0
    for path, arr, driver in [
        (dem, np.full((4, 4), 1800, dtype=np.float32), "GTiff"),
        (grids / "roi_alpine_100.asc", np.where(roi, 1, -9999).astype(np.int16), "AAIGrid"),
    ]:
        with rasterio.open(path, "w", driver=driver, dtype=arr.dtype, width=4, height=4, count=1,
                           transform=from_origin(0, 400, 100, 100), crs="EPSG:25832", nodata=-9999) as src:
            src.write(arr, 1)
    monkeypatch.setattr("openamundsen_da.api.prepare_scf_observations", lambda *args, **kwargs: None)
    prepared = prepare_project(project)
    manifest = load_manifest(prepared.manifest_path)
    terrain = [project / name for name in manifest["terrain_units"]]
    assert all(path.is_file() for path in terrain)
    with rasterio.open(terrain[0]) as src:
        assert src.nodata == 0 and src.dtypes[0] == "int32"
        np.testing.assert_array_equal(src.read(1), roi)
    assert prepare_project(project).status is WorkflowStatus.REUSED

    project_yaml.write_text(project_yaml.read_text().replace(
        "slope_classes: true", "slope_classes: [{min_deg: 0, pool_aspects: false}, {min_deg: 15, pool_aspects: true}]",
    ))
    with pytest.raises(ProjectPreparationError, match="inputs differ"):
        prepare_project(project)
    prepare_project(project, overwrite=True)
    assert "lt15,all" in terrain[1].read_text()
    assert prepare_project(project).status is WorkflowStatus.REUSED

    # A verified preparation may own files under results before the first run.
    def stop_at_admission(*args: object) -> None:
        raise RuntimeError("reached storage admission")

    monkeypatch.setattr("openamundsen_da.pipeline.project.preadmit_project_storage", stop_at_admission)
    with pytest.raises(RuntimeError, match="reached storage admission"):
        run_project(project)

    terrain[1].write_text("changed\n")
    with pytest.raises(ProjectPreparationError, match="outputs differ"):
        prepare_project(project)
    prepare_project(project, overwrite=True)
    with rasterio.open(dem, "r+") as src:
        src.write(np.full((4, 4), 2050, dtype=np.float32), 1)
    with pytest.raises(ProjectPreparationError, match="inputs differ"):
        prepare_project(project)
    with pytest.raises(ProjectRunError, match="inputs changed"):
        run_project(project)
    project_yaml.write_text(original)
    prepare_project(project, overwrite=True)
    assert not any(path.exists() for path in terrain)
