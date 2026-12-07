from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box
import yaml

from openamundsen_da.benchmark import optical_scores as scores
from openamundsen_da.benchmark.optical_reference import OpticalReferenceSettings
from openamundsen_da.methods.pf.terrain_analysis import analyze_terrain_event
from openamundsen_da.methods.pf.weights import write_event_weights
from openamundsen_da.terrain_units import terrain_unit_paths
from openamundsen_da.util.da_observables import weights_csv_name


def _raster(path, values, nodata=-9999, dtype="float32"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", width=4, height=1, count=1, dtype=dtype,
        transform=from_origin(400000, 5200100, 100, 100), crs="EPSG:32632", nodata=nodata,
    ) as dst:
        dst.write(np.asarray([values], dtype=dtype), 1)


def _project(tmp_path: Path, *, spatial: bool, accepted_units=(1, 2)):
    setup = tmp_path / "demo"
    project = setup / "projects" / "test"
    step = project / "steps" / "step_01"
    step.mkdir(parents=True)
    (setup / "demo.yml").write_text(yaml.safe_dump({
        "domain": "demo", "resolution": 100, "crs": "EPSG:32632", "output_data": {"grids": {"format": "geotiff"}},
    }))
    (project / "test.yml").write_text(yaml.safe_dump({
        "obs": {"snowcover": {"dir": "obs", "classes": {"valid": list(range(101)), "cloud": [205]}}},
        "data_assimilation": {
            "spatial_mode": "semi_distributed" if spatial else "domain_wide",
            "h_of_x": {"method": "depth_threshold", "variable": "hs", "params": {"h0": 0.03}},
            "assimilation_events": [{"date": "2023-02-01", "variable": "scf", "product": "OPTICAL"}],
        },
    }))
    (step / "step_01.yml").write_text("start_date: '2023-02-01'\n")
    (setup / "env").mkdir()
    gpd.GeoDataFrame(geometry=[box(400000, 5200000, 400400, 5200100)], crs="EPSG:32632").to_file(setup / "env/roi.gpkg")
    _raster(setup / "grids/dem.tif", [1, 1, 1, 1])
    _raster(setup / "obs/scene.tif", [60, 0, 100, 100])
    grids = {"member_001": [1, 0, -9999, 1], "member_002": [0, 1, 1, 1], "open_loop": [0, 1, 1, -9999]}
    for member, values in grids.items():
        results = step / "ensembles" / "prior" / member / "results"
        _raster(results / "snowdepth_instantaneous_2023-02-01T1100.tif", values)
        # A lookup using the event date instead of the acquisition would produce a different prediction.
        _raster(results / "snowdepth_instantaneous_2023-02-01T0000.tif", [1, 1, 1, 1])
    members = ["member_001", "member_002"]
    scene = dict(source="scene.tif", observation_time="2023-02-01T10:55:00Z",
                 matched_model_time="2023-02-01T11:00:00", time_source="cf_time_coordinate", time_quality="verified")
    if spatial:
        _raster(terrain_unit_paths(project)[0], [1, 2, 1, 0], nodata=0, dtype="int32")
        evidence = pd.DataFrame({
            "unit_id": [2, 2, 1, 1], "member_id": members * 2, "accepted": True, "reason": "accepted",
            "log_likelihood": np.log([.25, .75, .75, .25]), **scene,
        })
        evidence["accepted"] = evidence.unit_id.isin(accepted_units)
        evidence.loc[~evidence.accepted, ["log_likelihood", "reason"]] = [np.nan, "insufficient_coverage"]
        analyze_terrain_event(
            step_dir=step, previous_step_dir=None, unit_ids=[1, 2], member_ids=members, evidence=evidence,
            event_key="2023-02-01:scf", seed=1, ess_threshold=2,
        )
    else:
        # Store members in reverse order. Membership must be joined by ID.
        frame = pd.DataFrame({
            "member_id": members[::-1], "prior_weight": [.25, .75], "weight": [.75, .25],
            "prior_log_weight": np.log([.25, .75]), "log_weight": np.log([.75, .25]),
            "log_likelihood": np.log([.75, .25]) - np.log([.25, .75]), "prior_ess": 1.6,
            "posterior_ess": 1.6, "resampling_threshold": 2, "resampled": True, "accepted": True, **scene,
        })
        path = step / "assim" / weights_csv_name("scf", datetime(2023, 2, 1))
        write_event_weights(path, frame, project_dir=project, step_dir=step)
    return setup, project


@pytest.mark.parametrize("spatial", [False, True])
def test_paired_optical_scores_use_exact_member_fields_and_pre_resampling_weights(tmp_path, spatial, monkeypatch):
    setup, project = _project(tmp_path, spatial=spatial)
    kwargs = dict(
        setup_dir=setup, project_dir=project, results_dir=project / "results/benchmark",
        settings=OpticalReferenceSettings(50, (80,), 50, (90,)),
    )
    path = scores.write_optical_update_scores(**kwargs)
    rows = pd.read_csv(path)
    assert rows["n_valid_cells"].tolist() == [2] * 4
    assert rows["n_snow_cells"].tolist() == [1, 1, 0, 0]
    primary = rows.loc[rows.primary].iloc[0]
    assert primary.stream == "assimilation_fit"
    assert primary.brier_control == 1
    assert primary.matched_model_time == "2023-02-01T11:00:00"
    # Local posterior snow probabilities are .75 in both cells. Domain-wide they are .25 and .75.
    assert primary.brier_prior == pytest.approx(.25 if spatial else .0625)
    assert primary.brier_posterior == pytest.approx(.3125 if spatial else .5625)
    assert rows.iloc[-1].brier_posterior == pytest.approx(.5625 if spatial else .3125)

    # A completed compact generation can reproduce the score rows without reading member rasters.
    monkeypatch.setattr(scores, "load_runtime_generation", lambda _: {"status": "complete"})
    monkeypatch.setattr(scores, "compute_model_scf_grid", lambda **_: pytest.fail("raw grid read after cleanup"))
    pd.testing.assert_frame_equal(pd.read_csv(scores.write_optical_update_scores(**kwargs)), rows)


def test_date_only_optical_evidence_is_rejected():
    with pytest.raises(ValueError, match="date-only"):
        scores.optical_scene_identity(pd.DataFrame([{
            "source": "scene.tif", "observation_time": "2023-02-01T00:00:00Z",
            "matched_model_time": "2023-02-01T00:00:00", "time_source": "midnight_fallback",
            "time_quality": "fallback_midnight",
        }]))


def test_empty_common_optical_support_reports_counts_and_missing_scores():
    missing = np.array([[np.nan]])
    identity = dict(source="scene", observation_time="", matched_model_time="", model_h0=.03, weight_sha256="")
    fields = scores.OpticalUpdateFields(**identity, control=missing, prior=missing, posterior=missing, accepted=True)
    row = scores._paired_scores(np.array([[0.]]), fields)
    assert row["n_valid_cells"] == row["n_snow_cells"] == 0
    assert all(np.isnan(row[key]) for key in ("brier_prior", "brier_posterior", "brier_control"))

def test_changed_domain_grid_cannot_be_scored_against_old_weights(tmp_path):
    setup, project = _project(tmp_path, spatial=False)
    grid = project / "steps/step_01/ensembles/prior/member_001/results/snowdepth_instantaneous_2023-02-01T1100.tif"
    _raster(grid, [0, 0, 0, 0])
    context, = scores.analysis_event_contexts(project, variables=["scf"])
    with pytest.raises(ValueError, match="differs from the event-weight input inventory"):
        scores.optical_update_fields(setup_dir=setup, project_dir=project, context=context)


def test_optical_settings_without_scheduled_scf_produce_no_update_score(tmp_path):
    setup, project = _project(tmp_path, spatial=False)
    path = project / "test.yml"
    path.write_text(path.read_text().replace("variable: scf", "variable: wet_snow"))
    assert scores.write_optical_update_scores(
        project_dir=project, setup_dir=setup, results_dir=project / "results/benchmark",
        settings=OpticalReferenceSettings(50, (), 90, ()),
    ) is None


def test_public_render_rescores_changed_threshold_from_retained_fields(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from openamundsen_da import api

    setup, project = _project(tmp_path, spatial=False)
    score_dir = project / "alternative_benchmark"
    first = scores.write_optical_update_scores(
        project_dir=project, setup_dir=setup, results_dir=score_dir, settings=OpticalReferenceSettings(50, (), 90, ()),
    )
    assert pd.read_csv(first).iloc[0].n_snow_cells == 1
    config_path = project / "test.yml"
    config = yaml.safe_load(config_path.read_text())
    config["run_mode"] = "single"
    config["data_assimilation"]["benchmark"] = {
        "output_dir": score_dir.name, "optical_reference": {"primary_fsc_percent": 80, "min_valid_area_percent": 90},
    }
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(api, "load_project_configuration", lambda _: SimpleNamespace(
        project=config, project_dir=project, setup_dir=setup,
    ))
    monkeypatch.setattr(scores, "compute_model_scf_grid", lambda **_: pytest.fail("render read model grids"))
    def render_outputs(path, *, max_workers):
        assert path == project
        assert max_workers == 3
        primary, = pd.read_csv(first).itertuples()
        assert primary.n_snow_cells == 0
        assert primary.brier_posterior == pytest.approx(.3125)
        return "rendered"
    monkeypatch.setattr(api, "render_required_project_outputs", render_outputs)
    assert api.render_project(project, max_workers=3) == "rendered"

@pytest.mark.parametrize(("accepted", "label", "count"), [((1,), "assimilation_fit", 1), ((), "no_update", 0)])
def test_terrain_likelihood_acceptance_reported_on_same_scored_cells(tmp_path, accepted, label, count):
    setup, project = _project(tmp_path, spatial=True, accepted_units=accepted)
    path = scores.write_optical_update_scores(
        project_dir=project, setup_dir=setup, results_dir=project / "results/benchmark",
        settings=OpticalReferenceSettings(50, (), 90, ()),
    )
    row, = pd.read_csv(path).itertuples()
    assert row.stream == label
    assert row.n_valid_cells == 2
    assert row.n_valid_cells_in_accepted_units == count
    if not accepted:
        assert row.brier_prior == row.brier_posterior


def test_legacy_compact_benchmark_replays_after_member_grids_are_retired(tmp_path):
    from openamundsen_da.benchmark.optical_support import optical_update_path
    from openamundsen_da.util.retention import apply_retention_batch

    setup, project = _project(tmp_path, spatial=False)
    options = dict(
        project_dir=project, setup_dir=setup, results_dir=project / "results/benchmark",
        settings=OpticalReferenceSettings(50, (), 90, ()),
    )
    before = pd.read_csv(scores.write_optical_update_scores(**options))
    grids = list(project.glob("steps/*/ensembles/prior/*/results/*.tif"))
    apply_retention_batch(
        project, artifact_class="member_grid", paths=grids,
        final_consumer="optical update scores", regeneration_recipe="run the model",
        retained_consumers=[optical_update_path(project, datetime(2023, 2, 1))],
        producer_manifest_payload={"test_grids": len(grids)},
    )
    assert all(not path.exists() for path in grids)
    pd.testing.assert_frame_equal(pd.read_csv(scores.write_optical_update_scores(**options)), before)
