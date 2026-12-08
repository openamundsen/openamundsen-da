"""Score a reserved satellite cohort against one DA run and its matched open loop."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr

from openamundsen_da.benchmark.optical_reference import classify_reference, read_optical_reference
from openamundsen_da.benchmark.radar_reference import radar_reference_scenes
from openamundsen_da.benchmark.withheld_inputs import read_probability, read_requests, read_run, reference_scenes
from openamundsen_da.manifests import sha256_file


def _mean_error(errors: np.ndarray, counts: np.ndarray, axis: int | tuple) -> np.ndarray:
    return np.divide(np.nansum(errors, axis=axis), counts, out=np.full(counts.shape, np.nan), where=counts > 0)


def _publish(out_dir: Path, scenes: list, winters: list, maps: xr.Dataset) -> dict[str, Path]:
    """Publish a complete report together. Repeated identical evaluations are idempotent."""
    prefix = f"withheld_{maps.attrs['variable']}"
    scenes_file = f"{prefix}_scenes.csv"
    winter_file = f"{prefix}_winter.csv"
    maps_file = f"{prefix}_maps.nc"
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        pd.DataFrame(scenes).to_csv(stage / scenes_file, index=False)
        pd.DataFrame(winters).to_csv(stage / winter_file, index=False)
        maps.to_netcdf(stage / maps_file, encoding={name: {"zlib": True} for name in maps if maps[name].ndim > 0})
        try:
            stage.rename(out_dir)
        except OSError:
            if not out_dir.is_dir() or set(p.name for p in out_dir.iterdir()) != {scenes_file, winter_file, maps_file}:
                raise
            # HDF5 creation metadata may differ between otherwise identical files.
            with xr.open_dataset(out_dir / maps_file) as previous:
                identical = maps.identical(previous)
            if not identical or any((out_dir / f).read_bytes() != (stage / f).read_bytes() for f in (scenes_file, winter_file)):
                raise ValueError(f"{out_dir} contains different results; choose a fresh output directory") from None

    return {"summary_path": out_dir / winter_file, "scenes_path": out_dir / scenes_file, "maps_path": out_dir / maps_file}


def _reference_definitions(run, variable, reference, cohort):
    if variable == "wet_snow":
        if reference is not None:
            raise ValueError("Radar references come from the project obs.wetsnow directory; omit --reference for wet_snow")
        ref = radar_reference_scenes(run.project, cohort, inputs=run.inputs)
        observation = np.where(ref.valid.values == 1, ref.wet_snow.values, np.nan)
        return ref, {}, [({"primary": True}, observation)], "wet_snow"

    if reference is None:
        raise ValueError("--reference is required for scf")
    ref = reference_scenes(reference, cohort)
    settings = read_optical_reference(run.project)
    if settings is None:
        raise ValueError("Configure data_assimilation.benchmark.optical_reference in the DA project")
    coords = {"fsc_percent": list(settings.fsc_thresholds), "min_valid_area_percent": list(settings.coverage_thresholds)}
    definitions = (
        (dict(fsc_percent=fsc, min_valid_area_percent=area,
              primary=(fsc, area) == (settings.primary_fsc_percent, settings.min_valid_area_percent)),
         classify_reference(ref.mean_fsc.values, ref.valid_area.values, fsc_threshold=fsc, coverage_threshold=area))
        for fsc, area in product(settings.fsc_thresholds, settings.coverage_thresholds)
    )
    return ref, coords, definitions, "mean_fsc"


def score_withheld(
    project_dir: Path, *, variable: str, open_loop: Path, reference: Path | None, requests: Path, winter: str, out_dir: Path,
) -> dict[str, Path]:
    """Report equally weighted scene Brier scores and per-cell improvement on paired support."""
    cohort = read_requests(requests, winter, variable)
    da = read_run(project_dir, cohort, variable=variable, reference=False)
    ol = read_run(open_loop, cohort, variable=variable, reference=True)
    differences = [key for key, value in da.pairing.items() if value != ol.pairing[key]]
    if differences:
        raise ValueError(f"Ensemble open loop differs from DA in matched inputs: {', '.join(differences)}")
    ref, reference_coords, definitions, reference_field = _reference_definitions(da, variable, reference, cohort)
    identity = dict(variable=variable, winter=winter, method=da.method, da_project=project_dir.name,
                    open_loop_project=open_loop.name, da_weight_basis=da.basis, open_loop_weight_basis=ol.basis)
    if variable == "wet_snow":
        identity.update(da.pairing["wet_snow_operator"])
    details = []
    da_grids, ol_grids = [], []
    for i, r in enumerate(cohort):
        da_field, da_source = read_probability(da, r, ref, variable)
        ol_field, ol_source = read_probability(ol, r, ref, variable)
        da_grids.append(da_field)
        ol_grids.append(ol_field)
        same_day = [
            f"{e.variable} {e.observation_time.isoformat()}" if e.observation_time else e.variable
            for e in da.events if e.date == r.acquired.date()
        ]
        reference_detail = ({"reference_sha256": str(ref.reference_sha256.values[i])} if variable == "wet_snow"
                            else {"model_hs_threshold_m": r.threshold})
        details.append(dict(**reference_detail, source_id=r.source, observation_time_utc=r.acquired.isoformat(),
                            model_time_local=r.model_time.isoformat(), model_time_utc=r.model_utc.isoformat(),
                            da_step=da_source["step"], open_loop_step=ol_source["step"],
                            da_probability_sha256=da_source["probability_sha256"],
                            open_loop_probability_sha256=ol_source["probability_sha256"],
                            same_day_assimilation=" | ".join(same_day)))
    da_grids, ol_grids = np.stack(da_grids), np.stack(ol_grids)
    paired = np.isfinite(da_grids) & np.isfinite(ol_grids) & (ref.eligible.values == 1)
    scene_rows, winter_rows, map_fields = [], [], []
    positive_count = "n_wet_cells" if variable == "wet_snow" else "n_snow_cells"
    for definition, obs in definitions:
        obs = np.where(paired, obs, np.nan)
        valid = np.isfinite(obs)
        by_scene = valid.sum(axis=(1, 2))
        by_cell = valid.sum(axis=0)
        da_errors = np.square(da_grids - obs)
        ol_errors = np.square(ol_grids - obs)
        da_bs = _mean_error(da_errors, by_scene, axis=(1, 2))
        ol_bs = _mean_error(ol_errors, by_scene, axis=(1, 2))
        for i, detail in enumerate(details):
            scene_rows.append({**identity, **detail, **definition, "n_valid_cells": by_scene[i],
                               positive_count: np.count_nonzero(obs[i] == 1), "brier_da": da_bs[i],
                               "brier_open_loop": ol_bs[i], "brier_improvement": ol_bs[i] - da_bs[i]})
        # A requested scene without any paired cells also makes the winter comparison undefined.
        da_mean, ol_mean = da_bs.mean(), ol_bs.mean()
        reason = "defined"
        if (by_scene == 0).any():
            reason = "empty_scene"
        elif ol_mean == 0:
            reason = "zero_open_loop_brier"
        winter_rows.append({**identity, **definition, "n_scenes": len(cohort),
                            "n_scored_scenes": np.count_nonzero(by_scene), "n_cell_dates": by_scene.sum(),
                            "mean_brier_da": da_mean, "mean_brier_open_loop": ol_mean,
                            "brier_skill_score": 1 - da_mean / ol_mean if reason == "defined" else np.nan,
                            "skill_status": reason})
        da_map = _mean_error(da_errors, by_cell, axis=0)
        ol_map = _mean_error(ol_errors, by_cell, axis=0)
        map_fields.append((da_map, ol_map, ol_map - da_map, by_cell))

    mapping = ref[reference_field].attrs["grid_mapping"]
    attrs = {**identity, "requests_sha256": sha256_file(requests)}
    if reference is not None:
        attrs["reference_sha256"] = sha256_file(reference)
    maps = xr.Dataset(coords={**reference_coords, "x": ref.x, "y": ref.y}, attrs=attrs)
    maps[mapping] = ref[mapping]
    dims = (*reference_coords, "y", "x")
    for name, fields in zip(("brier_da", "brier_open_loop", "brier_improvement", "n_valid_scenes"), zip(*map_fields), strict=True):
        maps[name] = (dims, np.stack(fields).reshape(tuple(maps.sizes[d] for d in dims)),
                      {"grid_mapping": mapping, "units": "1"})
    maps.brier_improvement.attrs["long_name"] = "Mean open-loop Brier score minus mean DA Brier score on paired dates"
    return _publish(out_dir, scene_rows, winter_rows, maps)
