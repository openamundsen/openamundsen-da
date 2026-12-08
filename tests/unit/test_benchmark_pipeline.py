from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from openamundsen_da.benchmark.pipeline import core as pipeline_mod


def _write_yaml(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).strip() + "\n", encoding="utf-8")


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x\n", encoding="utf-8")


def _setup_project(tmp_path: Path) -> tuple[Path, Path, Path]:
    setup_dir = tmp_path / "setup"
    project_dir = setup_dir / "projects" / "project_2022_2023"
    step_dir = project_dir / "steps" / "step_00_init"

    _write_yaml(
        setup_dir / "demo.yml",
        """
        resolution: 100
        """,
    )
    _write_yaml(
        project_dir / "project_2022_2023.yml",
        """
        start_date: '2023-01-01'
        end_date: '2023-01-02'
        data_assimilation:
          wet_snow:
            classification_threshold_percent: 12.5
        """,
    )
    _write_yaml(
        step_dir / "step_00.yml",
        """
        start_date: '2023-01-01 00:00:00'
        end_date: '2023-01-02 23:00:00'
        """,
    )
    return setup_dir, project_dir, step_dir


def _write_complete_fraction_outputs(step_dir: Path, filename: str) -> None:
    base = step_dir / "ensembles" / "prior"
    _touch(base / "open_loop" / "results" / filename)
    _touch(base / "member_001" / "results" / filename)
    _touch(base / "member_002" / "results" / filename)


def test_benchmark_prerequisites_reuse_existing_outputs_during_project_run(tmp_path, monkeypatch) -> None:
    setup_dir, project_dir, step_dir = _setup_project(tmp_path)
    _write_complete_fraction_outputs(step_dir, "point_scf_roi.csv")
    _write_complete_fraction_outputs(step_dir, "point_wet_snow_roi.csv")

    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(pipeline_mod, "ensure_setup_roi_vector", lambda _setup_dir: _setup_dir / "env" / "roi.gpkg")
    monkeypatch.setattr(pipeline_mod, "resolve_landcover_mask", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        pipeline_mod,
        "compute_step_scf_daily_for_all_members",
        lambda **kwargs: calls.append(("scf", bool(kwargs["overwrite"]))),
    )
    monkeypatch.setattr(
        pipeline_mod,
        "classify_step_wet_snow",
        lambda **kwargs: calls.append(("wet_classify", bool(kwargs["overwrite"]))),
    )
    monkeypatch.setattr(
        pipeline_mod,
        "compute_step_wet_snow_daily_for_all_members",
        lambda **kwargs: calls.append(("wet_daily", bool(kwargs["overwrite"]))),
    )

    pipeline_mod.ensure_benchmark_prerequisites(
        project_dir=project_dir,
        setup_dir=setup_dir,
        variables=("scf", "wet_snow"),
        overwrite=True,
        reuse_existing_prerequisites=True,
    )

    assert calls == []


def test_benchmark_prerequisites_backfill_missing_outputs_without_overwrite(tmp_path, monkeypatch) -> None:
    setup_dir, project_dir, step_dir = _setup_project(tmp_path)
    _write_complete_fraction_outputs(step_dir, "point_scf_roi.csv")
    _touch(step_dir / "ensembles" / "prior" / "open_loop" / "results" / "point_wet_snow_roi.csv")
    _touch(step_dir / "ensembles" / "prior" / "member_001" / "results" / "point_wet_snow_roi.csv")

    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(pipeline_mod, "ensure_setup_roi_vector", lambda _setup_dir: _setup_dir / "env" / "roi.gpkg")
    monkeypatch.setattr(pipeline_mod, "resolve_landcover_mask", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        pipeline_mod,
        "compute_step_scf_daily_for_all_members",
        lambda **kwargs: calls.append(("scf", bool(kwargs["overwrite"]))),
    )
    monkeypatch.setattr(
        pipeline_mod,
        "classify_step_wet_snow",
        lambda **kwargs: calls.append(("wet_classify", bool(kwargs["overwrite"]))),
    )
    monkeypatch.setattr(
        pipeline_mod,
        "compute_step_wet_snow_daily_for_all_members",
        lambda **kwargs: calls.append(("wet_daily", bool(kwargs["overwrite"]))),
    )

    pipeline_mod.ensure_benchmark_prerequisites(
        project_dir=project_dir,
        setup_dir=setup_dir,
        variables=("scf", "wet_snow"),
        overwrite=True,
        reuse_existing_prerequisites=True,
    )

    assert calls == [("wet_classify", False), ("wet_daily", False)]


def test_benchmark_prerequisites_overwrite_still_forces_recompute(tmp_path, monkeypatch) -> None:
    setup_dir, project_dir, step_dir = _setup_project(tmp_path)
    _write_complete_fraction_outputs(step_dir, "point_scf_roi.csv")
    _write_complete_fraction_outputs(step_dir, "point_wet_snow_roi.csv")

    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(pipeline_mod, "ensure_setup_roi_vector", lambda _setup_dir: _setup_dir / "env" / "roi.gpkg")
    monkeypatch.setattr(pipeline_mod, "resolve_landcover_mask", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        pipeline_mod,
        "compute_step_scf_daily_for_all_members",
        lambda **kwargs: calls.append(("scf", bool(kwargs["overwrite"]))),
    )
    monkeypatch.setattr(
        pipeline_mod,
        "classify_step_wet_snow",
        lambda **kwargs: calls.append(("wet_classify", bool(kwargs["overwrite"]))),
    )
    monkeypatch.setattr(
        pipeline_mod,
        "compute_step_wet_snow_daily_for_all_members",
        lambda **kwargs: calls.append(("wet_daily", bool(kwargs["overwrite"]))),
    )

    pipeline_mod.ensure_benchmark_prerequisites(
        project_dir=project_dir,
        setup_dir=setup_dir,
        variables=("scf", "wet_snow"),
        overwrite=True,
        reuse_existing_prerequisites=False,
    )

    assert calls == [("scf", True), ("wet_classify", True), ("wet_daily", True)]


def test_benchmark_prerequisites_pass_wet_snow_classification_config(tmp_path, monkeypatch) -> None:
    setup_dir, project_dir, _step_dir = _setup_project(tmp_path)
    _write_yaml(
        project_dir / "project_2022_2023.yml",
        """
        start_date: '2023-01-01'
        end_date: '2023-01-02'
        data_assimilation:
          wet_snow:
            classification_method: liquid_water_amount
            liquid_water_amount_threshold_mm: 5.0
        """,
    )

    calls: list[dict] = []
    monkeypatch.setattr(pipeline_mod, "ensure_setup_roi_vector", lambda _setup_dir: _setup_dir / "env" / "roi.gpkg")
    monkeypatch.setattr(pipeline_mod, "resolve_landcover_mask", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(pipeline_mod, "classify_step_wet_snow", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(pipeline_mod, "compute_step_wet_snow_daily_for_all_members", lambda **_kwargs: None)

    pipeline_mod.ensure_benchmark_prerequisites(
        project_dir=project_dir,
        setup_dir=setup_dir,
        variables=("wet_snow",),
        overwrite=True,
        reuse_existing_prerequisites=False,
    )

    assert calls
    assert calls[0]["classification_method"] == "liquid_water_amount"
    assert calls[0]["liquid_water_amount_threshold_mm"] == pytest.approx(5.0)


def test_load_benchmark_config_accepts_performance_score_exclusions(tmp_path: Path) -> None:
    setup_dir, project_dir, _step_dir = _setup_project(tmp_path)
    _write_yaml(
        project_dir / "project_2022_2023.yml",
        """
        start_date: '2023-01-01'
        end_date: '2023-01-02'
        data_assimilation:
          wet_snow:
            classification_threshold_percent: 12.5
          benchmark:
            independent_variables: [station_swe]
            performance_scores_exclude_variables: [station_swe, wet_snow_fraction]
            score_station_sigma_threshold: 200
        """,
    )

    cfg = pipeline_mod.load_benchmark_config(project_dir)

    assert cfg.output_dir == project_dir / "results" / "benchmark"
    assert cfg.independent_variables == ("station_swe",)
    assert cfg.performance_scores_exclude_variables == ("station_swe", "wet_snow")
    assert cfg.score_station_sigma_threshold == pytest.approx(200.0)


def test_normalize_variable_keeps_wet_snow_line_distinct() -> None:
    assert pipeline_mod._normalize_variable("wet_snow_line") == "wet_snow_line"
    assert pipeline_mod._normalize_variable("wet_snow_fraction") == "wet_snow"


def test_load_benchmark_config_rejects_invalid_performance_score_exclusion(tmp_path: Path) -> None:
    _setup_project(tmp_path)
    project_dir = tmp_path / "setup" / "projects" / "project_2022_2023"
    _write_yaml(
        project_dir / "project_2022_2023.yml",
        """
        start_date: '2023-01-01'
        end_date: '2023-01-02'
        data_assimilation:
          wet_snow:
            classification_threshold_percent: 12.5
          benchmark:
            performance_scores_exclude_variables: [bogus_variable]
        """,
    )

    with pytest.raises(ValueError, match="bogus_variable"):
        pipeline_mod.load_benchmark_config(project_dir)


def test_load_benchmark_config_rejects_invalid_station_score_sigma_threshold(tmp_path: Path) -> None:
    _setup_project(tmp_path)
    project_dir = tmp_path / "setup" / "projects" / "project_2022_2023"
    _write_yaml(
        project_dir / "project_2022_2023.yml",
        """
        start_date: '2023-01-01'
        end_date: '2023-01-02'
        data_assimilation:
          wet_snow:
            classification_threshold_percent: 12.5
          benchmark:
            score_station_sigma_threshold: nope
        """,
    )

    with pytest.raises(ValueError, match="score_station_sigma_threshold"):
        pipeline_mod.load_benchmark_config(project_dir)


def test_load_benchmark_config_rejects_non_positive_station_score_sigma_threshold(tmp_path: Path) -> None:
    _setup_project(tmp_path)
    project_dir = tmp_path / "setup" / "projects" / "project_2022_2023"
    _write_yaml(
        project_dir / "project_2022_2023.yml",
        """
        start_date: '2023-01-01'
        end_date: '2023-01-02'
        data_assimilation:
          wet_snow:
            classification_threshold_percent: 12.5
          benchmark:
            score_station_sigma_threshold: 0
        """,
    )

    with pytest.raises(ValueError, match="score_station_sigma_threshold"):
        pipeline_mod.load_benchmark_config(project_dir)


def test_all_rejected_terrain_events_publish_zero_cases_and_remove_stale_plot(tmp_path, monkeypatch):
    import json
    import pandas as pd

    from openamundsen_da.methods.pf.terrain_analysis import analyze_terrain_event

    setup, project, step = _setup_project(tmp_path)
    _write_yaml(setup / "demo.yml", "resolution: 100\ntimestep: 1h\ntimezone: 0")
    config_path = project / f"{project.name}.yml"
    _write_yaml(config_path, """
        start_date: '2023-01-01'
        end_date: '2023-01-02'
        data_assimilation:
          spatial_mode: semi_distributed
          assimilation_events:
            - {date: '2023-01-02', variable: scf, product: optical}
    """)
    monkeypatch.setattr(pipeline_mod, "ensure_benchmark_prerequisites", lambda **kwargs: None)
    kwargs = dict(project_dir=project, setup_dir=setup, plots=False)
    members = ["member_001", "member_002"]
    evidence = pd.DataFrame({
        "unit_id": [1, 1], "member_id": members, "accepted": False,
        "reason": "no_valid_observed_area", "log_likelihood": float("nan"),
        "value_obs": float("nan"), "value_model": float("nan"), "open_loop_value": float("nan"),
        "matched_model_time": "2023-01-02T00:00:00",
    })
    analysis = dict(step_dir=step, previous_step_dir=None, unit_ids=[1], member_ids=members,
                    seed=10, ess_threshold=1.5, overwrite=True)
    with pytest.raises(FileNotFoundError, match="Missing terrain analysis manifest"):
        pipeline_mod.run_project_benchmark(**kwargs)

    analyze_terrain_event(**analysis, event_key="2023-01-02:scf", evidence=evidence)
    stale = pipeline_mod.project_plot_assim_scores_dir(project) / "performance_scores.png"
    _touch(stale)
    stale_optical = project / "results/benchmark/optical_update_brier.csv"
    _touch(stale_optical)
    outputs = pipeline_mod.run_project_benchmark(**kwargs)
    assert not stale_optical.exists()
    assert "optical_update_brier" not in outputs
    manifest = json.loads(outputs["manifest"].read_text())
    assert manifest["status"] == "no_accepted_observations"
    assert manifest["case_rows"] == manifest["event_rows"] == manifest["project_rows"] == 0
    assert not stale.exists()
    for path in outputs.values():
        if path.suffix == ".csv":
            assert pd.read_csv(path).empty
    assert {"score_set", "representation", "crpss", "ner", "zskill"} <= set(pd.read_csv(outputs["event_scores"]).columns)

    # Simulate case extraction unexpectedly losing genuinely accepted observations.
    monkeypatch.setattr(pipeline_mod, "extract_continuous_cases", lambda **kwargs: [])
    monkeypatch.setattr(pipeline_mod, "extract_analysis_cases", lambda **kwargs: [])
    analyze_terrain_event(**analysis, event_key="2023-01-02:scf",
                          evidence=evidence.assign(accepted=True, reason="accepted", log_likelihood=0.))
    with pytest.raises(ValueError, match="no usable observation/model cases"):
        pipeline_mod.run_project_benchmark(**kwargs)
    analyze_terrain_event(**analysis, event_key="2023-01-02:scf", evidence=evidence)
    config_path.write_text(config_path.read_text().replace("semi_distributed", "domain_wide"))
    with pytest.raises(ValueError, match="no usable observation/model cases"):
        pipeline_mod.run_project_benchmark(**kwargs)
