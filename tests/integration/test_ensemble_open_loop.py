"""Real-model Rofental acceptance for a continuous, unassimilated ensemble."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
import yaml


EXAMPLE = Path(__file__).resolve().parents[2] / "examples/rofental"
MEMBERS = ("member_001", "member_002")
# A pre-update model-clock check and a held-out Sentinel-2 acquisition from the shipped catalog.
VERIFICATION_TIMES = ("2022-10-01T11:00:00Z", "2022-10-03T10:17:49.024Z")


def _make_projects(root: Path, forcing_mode: str) -> tuple[Path, Path]:
    """Make an ES2 pair with identical forcing, a three-hour clock and one PF update."""
    setup = root / "rofental"
    shutil.copytree(EXAMPLE, setup, ignore=shutil.ignore_patterns("planner", "projects"))
    setup_yaml = setup / "rofental.yml"
    setup_config = yaml.safe_load(setup_yaml.read_text())
    setup_config["resolution"] = 500
    setup_yaml.write_text(yaml.safe_dump(setup_config, sort_keys=False))
    original = EXAMPLE / "projects/project_2022_2023/project_2022_2023.yml"
    projects = []
    for name in ("segmented", "continuous"):
        project = setup / "projects" / name
        project.mkdir(parents=True)
        config = yaml.safe_load(original.read_text())
        config.update(start_date="2022-10-01", end_date="2022-10-04 21:00")
        da = config["data_assimilation"]
        da["prior_forcing"]["ensemble_size"] = len(MEMBERS)
        da.pop("rejuvenation")
        if forcing_mode == "stationary":
            da["forcing_persistence"] = {
                "air_temperature": {"decorrelation_hours": 48},
                "precipitation": {"decorrelation_hours": 24},
            }
        else:
            da["random_walk"] = {
                "interval": "6h",
                "air_temperature": {"std_24h": 0},
                "dew_point": {"std_24h": 0},
                "precipitation": {"std_24h": 0.1 if forcing_mode == "walk" else 0, "centering": "mean"},
                "shortwave": {"std_24h": 0},
            }
        da["output"]["verification"] = {
            "snow_presence_probability": {"times": list(VERIFICATION_TIMES)},
            "wet_snow_probability": {"times": [VERIFICATION_TIMES[-1]]},
        }
        if name == "segmented":
            da["assimilation_events"] = [{"date": "2022-10-02", "variable": "station_hs"}]
            # ESS >= 1 for any normalized distribution, so the PF keeps every member.
            da["resampling"] = {"algorithm": "systematic", "seed": 42, "ess_threshold": 1}
        else:
            da["method"] = "ensemble_open_loop"
            for variable in da["output"]["grids"]["variables"]:
                variable["metrics"] = ["open_loop", "ens_mean", "ens_std"]
            del da["assimilation_events"], da["resampling"]
        (project / f"{name}.yml").write_text(yaml.safe_dump(config, sort_keys=False))
        projects.append(project)
    return projects[0], projects[1]


def _execute(project: Path) -> None:
    env = os.environ.copy()
    for key in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    for args in (["prepare", str(project)], ["run", str(project), "--max-workers", "2"]):
        with (project / f"{args[0]}.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-m", "openamundsen_da.cli", *args],
                env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
            )


@pytest.mark.parametrize("forcing_mode", ["fixed", "walk", "stationary"])
def test_continuous_reference_matches_identity_ancestry(tmp_path, forcing_mode):
    segmented, continuous = _make_projects(tmp_path, forcing_mode)
    _execute(segmented)
    _execute(continuous)
    _check_outputs(segmented, continuous)


def _snow_fields(step: Path, member: str) -> xr.Dataset:
    with xr.open_dataset(step / "ensembles/prior" / member / "results/output_grids.nc") as source:
        fields = source[["snowdepth_instantaneous", "swe_instantaneous"]]
        time_dim = fields.snowdepth_instantaneous.dims[0]
        return fields.rename({time_dim: "time"}).load() if time_dim != "time" else fields.load()


def _check_outputs(segmented: Path, continuous: Path) -> None:
    first, second = sorted((segmented / "steps").glob("step_*"))
    (season,) = (continuous / "steps").glob("step_*")
    assert season.name == first.name == "step_00_init"
    (mapping_path,) = (first / "assim").glob("resample_indices_*.csv")
    mapping = pd.read_csv(mapping_path).set_index("posterior_member_id")
    assert mapping.source_member_id.to_dict() == {name: name for name in MEMBERS}

    initial_draws = [
        json.loads((step / "assim/prior_forcing_manifest.json").read_text())["members"]
        for step in (season, first)
    ]
    assert initial_draws[0] == initial_draws[1]
    seasonal_weights = pd.read_csv(season / "assim/prior_weights.csv").set_index("member_id")
    assert seasonal_weights.weight.to_dict() == {name: 0.5 for name in MEMBERS}

    reference_depths = []
    for name in (*MEMBERS, "open_loop"):
        expected = xr.concat([_snow_fields(first, name), _snow_fields(second, name)], dim="time")
        actual = _snow_fields(season, name)
        xr.testing.assert_equal(actual, expected)
        assert actual.sizes["time"] == 32
        if name in MEMBERS:
            reference_depths.append(actual.snowdepth_instantaneous)
            checkpoints = [
                json.loads((step / "ensembles/prior" / name / "terminal_forcing.json").read_text())
                for step in (second, season)
            ]
            assert checkpoints[0] == checkpoints[1]

    depths = xr.concat(reference_depths, dim="member")
    grids = continuous.parents[1] / "grids"
    with rasterio.open(grids / "roi_rofental_500.asc") as roi, rasterio.open(grids / "lc_rofental_500.asc") as landcover:
        eligible = (roi.read(1) > 0) & ~np.isin(landcover.read(1), [2, 3, 13])
    seen_times = []
    has_member_disagreement = False
    directory = continuous / "results/verification/snow_presence_probability"
    for path in sorted(directory.glob("*.nc")):
        with xr.open_dataset(path) as output:
            assert output.attrs["weight_basis"] == "uniform_no_assimilation"
            assert output.attrs["member_count"] == 2
            model_time = pd.Timestamp(output.attrs["model_time"])
            seen_times.extend(pd.Timestamp(t) for t in json.loads(output.attrs["observation_times_utc"]))
            assert output.attrs["model_hs_threshold_m"] == 0.03
            expected = (depths.sel(time=model_time) > 0.03).mean("member")
            probability = output.snow_presence_probability.isel(time=0)
            np.testing.assert_array_equal(np.isfinite(probability), eligible)
            np.testing.assert_array_equal(probability.values[eligible], expected.values[eligible])
            has_member_disagreement |= bool((probability == 0.5).any())
    assert seen_times == [pd.Timestamp(t) for t in VERIFICATION_TIMES]
    assert has_member_disagreement
    for project, step, basis in ((segmented, second, "domain_window_entry"), (continuous, season, "uniform_no_assimilation")):
        path, = (project / "results/verification/wet_snow_probability").glob("*.nc")
        weights = pd.read_csv(step / "assim/prior_weights.csv").set_index("member_id").weight
        with xr.open_dataset(path) as output:
            assert output.weight_basis == basis and output.classification_threshold_percent == 0.4
            assert json.loads(output.observation_times_utc) == [pd.Timestamp(VERIFICATION_TIMES[-1]).isoformat()]
            model_time = pd.Timestamp(output.model_time)
            expected = np.zeros(eligible.shape)
            for name in MEMBERS:
                with xr.open_dataset(step / "ensembles/prior" / name / "results/output_grids.nc") as source:
                    hs, lwc = source.snowdepth_instantaneous, source.liquid_water_content_instantaneous
                    depth = hs.sel({hs.dims[0]: model_time})
                    water = lwc.sel({lwc.dims[0]: model_time}).sum("snow_layer", skipna=False).fillna(0)
                    wet = (depth > 0.005) & (water >= 1000 * depth * 0.004)
                    expected += weights.loc[name] * wet.values
            np.testing.assert_array_equal(np.isfinite(output.wet_snow_probability[0]), eligible)
            np.testing.assert_allclose(output.wet_snow_probability.values[0, eligible], expected[eligible])
        for suffix in ("project_perf_metrics.csv", "project_perf.png"):
            assert (project / "results/plots/perf" / suffix).stat().st_size > 0
