"""Member and completed-project reuse must preserve recorded PBS trajectories."""

from types import SimpleNamespace

import pytest

from openamundsen_da.api import _pbs_member_manifests
from openamundsen_da.core.runner import _is_successful_run, _pbs_trajectory_inventory
from openamundsen_da.exceptions import ProjectRunError
from openamundsen_da.manifests import write_manifest_atomic


@pytest.mark.parametrize(("grid_format", "grids", "point_format", "points"), [
    ("netcdf", ["output_grids.nc"], "csv", ["point_A.csv"]),
    ("geotiff", ["swe_1.tif", "hs_1.tif"], "netcdf", ["output_timeseries.nc"]),
])
def test_reuse_detects_modified_grids_and_missing_points(tmp_path, grid_format, grids, point_format, points):
    project = tmp_path / "projects/test"
    step = project / "steps/step_00_init"
    step.mkdir(parents=True)
    (step / "00.yml").write_text("start_date: '2023-10-01'\nend_date: '2023-10-02'\n")
    output = SimpleNamespace(grids=SimpleNamespace(format=grid_format), timeseries=SimpleNamespace(format=point_format))
    model = SimpleNamespace(config=SimpleNamespace(output_data=output),
                            point_output=SimpleNamespace(points=[SimpleNamespace(name="A")]))
    config = SimpleNamespace(project_dir=project, project={"data_assimilation": {"prior_forcing": {"ensemble_size": 1}}})
    for member in ("open_loop", "member_001"):
        results = step / "ensembles/prior" / member / "results"
        results.mkdir(parents=True)
        for name in grids + points:
            (results / name).write_bytes(b"original")
        (results / "point_scf_roi.csv").write_bytes(b"derived diagnostic")
        inventory = _pbs_trajectory_inventory(results, model)
        assert sorted(row["path"] for row in inventory) == sorted(grids + points)
        manifest = results / "member_run.json"
        write_manifest_atomic(manifest, {"status": "success", "pbs_trajectories": inventory})
    assert _is_successful_run(manifest, {}, project, pbs_results=results)
    assert len(_pbs_member_manifests(config)) == 2

    (results / grids[0]).write_bytes(b"modified")
    assert not _is_successful_run(manifest, {}, project, pbs_results=results)
    with pytest.raises(ProjectRunError, match="PBS member trajectories"):
        _pbs_member_manifests(config)
    (results / grids[0]).write_bytes(b"original")
    (results / points[0]).unlink()
    assert not _is_successful_run(manifest, {}, project, pbs_results=results)
    with pytest.raises(ProjectRunError, match="PBS member trajectories"):
        _pbs_member_manifests(config)
