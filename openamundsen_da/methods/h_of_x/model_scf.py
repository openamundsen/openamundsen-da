"""openamundsen_da.methods.h_of_x.model_scf

Model-based Snow Cover Fraction (SCF) operator H(x).

This module derives an areal SCF in a given AOI from openAMUNDSEN
distributed outputs (snow depth/HS or SWE) for a single date and member.

Two supported per-pixel operators (both averaged over the AOI):

- Depth threshold (deterministic)
  I_snow = 1 if X > h0 else 0, SCF = mean(I_snow)

- Logistic (probabilistic)
  p_snow = 1 / (1 + exp(-k * (X - h0))), SCF = mean(p_snow)

Where X is either snow depth (HS, meters) or SWE (e.g., mm). The parameters
"h0" and "k" are interpreted in the same units as X and its inverse.

Notes
- This operator intentionally mirrors simple satellite SCF processing
  (thresholding) but stays flexible via the logistic variant for stability
  in data assimilation.
- AOI geometry is reprojected to the raster CRS if needed.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Literal, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger

from openamundsen_da.core.env import ensure_gdal_proj_from_conda, _read_yaml_file
from openamundsen_da.core.constants import (
    VAR_HS,
    VAR_SWE,
    HOFX_BLOCK,
    HOFX_METHOD,
    HOFX_VARIABLE,
    HOFX_PARAMS,
    HOFX_PARAM_H0,
    HOFX_PARAM_K,
    DA_BLOCK,
)
from openamundsen_da.util.loguru_utils import configure_cli_logger
from openamundsen_da.io.paths import (
    find_member_daily_grid_slice,
    member_id_from_results_dir,
    find_project_yaml,
    infer_project_dir,
    infer_setup_dir_from_project,
    list_step_dirs,
)
from openamundsen_da.io.model_grids import configured_model_grid_format
from openamundsen_da.util.landcover_mask import (
    LandcoverMaskConfig,
    deserialize_landcover_mask_config,
    resolve_landcover_mask,
    serialize_landcover_mask_config,
)
from openamundsen_da.util.grid_roi import read_grid_slice_roi_masked_array, valid_mask
from openamundsen_da.util.stats import sigmoid
from openamundsen_da.util.roi_grid import SetupGridSpec
from openamundsen_da.methods.daily_aoi_series import (
    compute_step_daily_series_for_all_members,
    step_start_end,
)


Variable = Literal["hs", "swe"]
Method = Literal["depth_threshold", "logistic"]


@dataclass
class SCFParams:
    """SCF operator parameters.

    Attributes
    ----------
    h0 : float
        Midpoint/threshold in the same units as the input variable (m for HS,
        mm for SWE if your SWE raster uses mm). For the threshold method, this
        is the cut-off; for logistic, it's the 50% point.
    k : float
        Slope in 1/units of X. Larger k means a sharper transition around h0.
        Ignored by the depth_threshold method.
    """

    h0: float = 0.05
    k: float = 80.0


def _parse_hofx_block(hofx: dict[str, Any]) -> tuple[str, str, SCFParams]:
    """Return H(x) settings from a config block, applying defaults where keys are missing."""
    method = str(hofx.get(HOFX_METHOD, "depth_threshold"))
    variable = str(hofx.get(HOFX_VARIABLE, "hs"))
    params = SCFParams()
    plist = hofx.get(HOFX_PARAMS) or {}
    if isinstance(plist, dict):
        if HOFX_PARAM_H0 in plist:
            params.h0 = float(plist[HOFX_PARAM_H0])
        if HOFX_PARAM_K in plist:
            params.k = float(plist[HOFX_PARAM_K])
    return method, variable, params


def load_hofx_from_project(project_dir: Path) -> tuple[str, str, SCFParams]:
    """Read required H(x) configuration from project YAML."""
    project_yaml = find_project_yaml(project_dir)
    cfg = _read_yaml_file(project_yaml) or {}
    da = cfg.get(DA_BLOCK, {}) if isinstance(cfg, dict) else {}
    hofx = da.get(HOFX_BLOCK)
    if not isinstance(hofx, dict):
        hofx = {}
    if not hofx:
        raise ValueError(f"Missing '{DA_BLOCK}.{HOFX_BLOCK}' section in {project_yaml}")
    return _parse_hofx_block(hofx)


def _grid_format_from_setup(setup_dir: Path) -> str:
    """Return the required configured model-grid format."""
    return configured_model_grid_format(setup_dir).value


def _valid_mask(x: np.ma.MaskedArray) -> np.ndarray:
    """Return boolean mask of valid (non-masked, finite) pixels."""
    return valid_mask(x)


def _apply_support_mask(x: np.ma.MaskedArray, support_mask: np.ndarray | None) -> np.ma.MaskedArray:
    """Restrict a masked array to an optional external boolean support mask."""
    if support_mask is None:
        return np.ma.array(x, copy=False)
    support = np.asarray(support_mask, dtype=bool)
    if support.shape != x.shape:
        raise ValueError(f"Support mask shape {support.shape} does not match raster shape {x.shape}")
    combined_mask = np.ma.getmaskarray(x) | (~support)
    return np.ma.array(np.ma.getdata(x), mask=combined_mask, copy=False)


def _scf_depth_threshold(x: np.ma.MaskedArray, h0: float) -> Tuple[int, int, float]:
    """Compute SCF using deterministic threshold (I = 1 if x > h0)."""
    valid = np.ma.array(_valid_mask(x), copy=False)
    n_valid = int(np.ma.filled(valid, False).sum())
    if n_valid == 0:
        raise ValueError("AOI contains no valid pixels for SCF computation")
    snow = np.ma.array(valid & (x > h0), copy=False)
    n_snow = int(np.ma.filled(snow, False).sum())
    scf = float(n_snow) / float(n_valid)
    return n_valid, n_snow, scf


def _scf_logistic(x: np.ma.MaskedArray, h0: float, k: float) -> Tuple[int, float]:
    """Compute SCF using logistic probability: mean(sigmoid(k * (x - h0)))."""
    valid = np.ma.array(_valid_mask(x), copy=False)
    n_valid = int(np.ma.filled(valid, False).sum())
    if n_valid == 0:
        raise ValueError("AOI contains no valid pixels for SCF computation")
    dx = np.clip((x - h0), a_min=-1e6, a_max=1e6)
    p = sigmoid(k * dx)
    scf = float(np.ma.array(p, copy=False)[valid].mean())
    return n_valid, scf


def compute_model_scf_grid(
    *,
    setup_dir: Path,
    project_dir: Path,
    results_dir: Path,
    aoi_path: Path,
    landcover_cfg: LandcoverMaskConfig | None = None,
    apply_landcover_mask: bool = True,
    date: datetime,
    variable: Variable = "hs",
    params: SCFParams | None = None,
    method: Method = "depth_threshold",
    expected_grid: SetupGridSpec | None = None,
) -> np.ndarray:
    """Return a full-grid snow-cover fraction field masked outside the ROI."""

    ensure_gdal_proj_from_conda()
    params = params or SCFParams()
    lc_cfg = None
    if apply_landcover_mask:
        lc_cfg = landcover_cfg or resolve_landcover_mask(Path(setup_dir), Path(project_dir))

    var = variable if variable in (VAR_HS, VAR_SWE) else VAR_HS
    preferred_format = _grid_format_from_setup(Path(setup_dir))
    slice_ = find_member_daily_grid_slice(
        Path(results_dir),
        f"{var}_instantaneous",
        date.isoformat(),
        preferred_format=preferred_format,
    )
    arr = read_grid_slice_roi_masked_array(
        slice_,
        Path(aoi_path),
        landcover_cfg=lc_cfg, expected_grid=expected_grid,
    )
    valid = _valid_mask(arr)
    out = np.full(arr.shape, np.nan, dtype=float)
    delta = np.ma.getdata(arr)[valid] - float(params.h0)
    if method == "logistic":
        out[valid] = sigmoid(float(params.k) * np.clip(delta, -1e6, 1e6))
    elif method == "depth_threshold":
        out[valid] = delta > 0
    else:
        raise ValueError(f"Unknown SCF method: {method}")
    return out


def compute_model_scf_binary_grid(
    *, setup_dir: Path, project_dir: Path, results_dir: Path, aoi_path: Path,
    landcover_cfg: LandcoverMaskConfig | None = None, apply_landcover_mask: bool = True,
    date: datetime, variable: Variable = "hs", params: SCFParams | None = None,
) -> np.ndarray:
    """Return the deterministic snow-cover classification for the model grid."""
    return compute_model_scf_grid(
        setup_dir=setup_dir, project_dir=project_dir, results_dir=results_dir, aoi_path=aoi_path,
        landcover_cfg=landcover_cfg, apply_landcover_mask=apply_landcover_mask, date=date,
        variable=variable, params=params, method="depth_threshold",
    )


def compute_model_scf(
    *,
    setup_dir: Path,
    project_dir: Path,
    results_dir: Path,
    aoi_path: Path,
    landcover_cfg: LandcoverMaskConfig | None = None,
    date: datetime,
    variable: Variable = "hs",
    method: Method = "depth_threshold",
    params: SCFParams | None = None,
    support_mask: np.ndarray | None = None,
) -> dict:
    """Compute model SCF for one member at an instantaneous model time.

    Parameters
    ----------
    results_dir : Path
        Path to member results directory (e.g., .../member_001/results).
    aoi_path : Path
        Vector file with single AOI polygon; reprojected to raster CRS if needed.
    date : datetime
        Matched model timestamp for which to read the instantaneous raster.
    variable : {"hs","swe"}
        Use snow depth (HS) or SWE raster for computation.
    method : {"depth_threshold","logistic"}
        SCF operator: deterministic threshold or logistic probability.
    params : SCFParams, optional
        Parameters for the operator; h0 in units of the variable, k in 1/units.

    Returns
    -------
    dict
        Dict with keys: date, member_id, variable, method, h0, k, n_valid, scf.
    """
    ensure_gdal_proj_from_conda()
    params = params or SCFParams()
    if landcover_cfg is not None:
        lc_cfg = landcover_cfg
    else:
        lc_cfg = resolve_landcover_mask(Path(setup_dir), Path(project_dir))

    var = variable if variable in (VAR_HS, VAR_SWE) else VAR_HS
    preferred_format = _grid_format_from_setup(Path(setup_dir))
    slice_ = find_member_daily_grid_slice(
        Path(results_dir),
        f"{var}_instantaneous",
        date.isoformat(),
        preferred_format=preferred_format,
    )
    arr = read_grid_slice_roi_masked_array(
        slice_,
        Path(aoi_path),
        landcover_cfg=lc_cfg,
    )

    full_arr = np.ma.array(arr, copy=False)
    eval_arr = _apply_support_mask(full_arr, support_mask)

    if method == "depth_threshold":
        n_valid_full, n_snow_full, scf_full = _scf_depth_threshold(full_arr, float(params.h0))
        if support_mask is None:
            n_valid, n_snow, scf = n_valid_full, n_snow_full, scf_full
        else:
            n_valid, n_snow, scf = _scf_depth_threshold(eval_arr, float(params.h0))
    elif method == "logistic":
        n_valid_full, scf_full = _scf_logistic(full_arr, float(params.h0), float(params.k))
        n_snow_full = int(round(scf_full * n_valid_full))  # pseudo-count for reporting only
        if support_mask is None:
            n_valid, scf = n_valid_full, scf_full
            n_snow = n_snow_full
        else:
            n_valid, scf = _scf_logistic(eval_arr, float(params.h0), float(params.k))
            n_snow = int(round(scf * n_valid))  # pseudo-count for reporting only
    else:
        raise ValueError(f"Unknown method: {method}")

    member_id = member_id_from_results_dir(Path(results_dir))
    return {
        "date": date.strftime("%Y-%m-%d"),
        "member_id": member_id,
        "variable": var,
        "method": method,
        "h0": float(params.h0),
        "k": float(params.k),
        "n_valid": int(n_valid),
        "n_snow": int(n_snow),
        "scf": float(scf),
        "n_valid_full_roi": int(n_valid_full),
        "n_snow_full_roi": int(n_snow_full),
        "scf_full_roi": float(scf_full),
        "raster": Path(slice_.path).name,
    }


def compute_member_scf_daily(
    *,
    setup_dir: Path,
    project_dir: Path,
    results_dir: Path,
    aoi_path: Path,
    landcover_cfg: LandcoverMaskConfig | None = None,
    start: datetime,
    end: datetime,
) -> pd.DataFrame:
    """Compute daily AOI-mean SCF for one member over a date range.

    Uses the same H(x) configuration as assimilation (data_assimilation.h_of_x)
    and reuses :func:`compute_model_scf` for each day where a daily raster is
    available. Missing rasters for particular days are skipped.

    Returns a DataFrame with columns ``time`` (datetime) and ``scf`` sorted by
    time.
    """
    method, variable, params = load_hofx_from_project(Path(project_dir))
    lc_cfg = landcover_cfg or resolve_landcover_mask(Path(setup_dir), Path(project_dir))

    # Normalize variable name for internal use
    var = variable if variable in (VAR_HS, VAR_SWE) else VAR_HS

    # Build daily date range (inclusive, based on calendar days)
    start_day = datetime(start.year, start.month, start.day)
    end_day = datetime(end.year, end.month, end.day)
    if end_day < start_day:
        return pd.DataFrame(columns=["time", "scf"])
    dates = pd.date_range(start_day, end_day, freq="D").to_pydatetime()

    times: list[datetime] = []
    scfs: list[float] = []
    for dt in dates:
        try:
            out = compute_model_scf(
                setup_dir=Path(setup_dir),
                project_dir=Path(project_dir),
                results_dir=Path(results_dir),
                aoi_path=Path(aoi_path),
                landcover_cfg=lc_cfg,
                date=dt,
                variable=var,  # type: ignore[arg-type]
                method=method,  # type: ignore[arg-type]
                params=params,
            )
        except FileNotFoundError:
            # No daily raster for this date -> skip
            continue
        except Exception as exc:
            logger.warning("SCF daily computation failed for {} at {}: {}", results_dir, dt.date(), exc)
            continue
        times.append(dt)
        scfs.append(float(out["scf"]))

    if not times:
        return pd.DataFrame(columns=["time", "scf"])
    df = pd.DataFrame({"time": times, "scf": scfs})
    return df.sort_values("time")


def _compute_member_scf_for_step_worker(
    results_dir: Path,
    aoi_path: Path,
    start: datetime,
    end: datetime,
    out_csv: Path,
    overwrite: bool,
    extra: Dict[str, Any],
) -> bool:
    """Worker: compute SCF daily series for a single member results dir."""
    lc_cfg = deserialize_landcover_mask_config(extra.get("landcover_cfg"))
    setup_dir = Path(extra["setup_dir"])
    project_dir = Path(extra["project_dir"])
    df = compute_member_scf_daily(
        setup_dir=setup_dir,
        project_dir=project_dir,
        results_dir=results_dir,
        aoi_path=aoi_path,
        landcover_cfg=lc_cfg,
        start=start,
        end=end,
    )
    if df.empty:
        return False
    if out_csv.exists() and not overwrite:
        return False
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return True


def compute_step_scf_daily_for_all_members(
    *,
    setup_dir: Path,
    project_dir: Path,
    step_dir: Path,
    aoi_path: Path,
    landcover_cfg: LandcoverMaskConfig | None = None,
    max_workers: int = 4,
    overwrite: bool = False,
) -> tuple[Path, ...]:
    """Compute daily model SCF for all prior members in a step.

    For the given ``step_dir``, this function:
    - Reads the step start/end dates from its YAML.
    - Discovers prior ensemble members (including open_loop when present).
    - In parallel across members, computes daily AOI-mean SCF time series
      using :func:`compute_member_scf_daily`.
    - Writes the result to ``<member>/results/point_scf_roi.csv`` for each
      member, which can then be used by the setup plotting utilities via
      ``var_col='scf'`` and ``station='point_scf_roi.csv'``.

    Existing CSVs are skipped unless ``overwrite=True``.
    """
    step_dir = Path(step_dir)
    setup_dir = Path(setup_dir)
    project_dir = Path(project_dir)
    aoi_path = Path(aoi_path)
    resolved_project = infer_project_dir(step_dir)
    if resolved_project.resolve() != project_dir.resolve():
        logger.warning(
            "Step {} resolves to project {}; overriding provided project_dir {}",
            step_dir,
            resolved_project,
            project_dir,
        )
        project_dir = resolved_project
    resolved_setup = infer_setup_dir_from_project(project_dir)
    if resolved_setup.resolve() != setup_dir.resolve():
        logger.warning(
            "Project {} resolves to setup {}; overriding provided setup_dir {}",
            project_dir,
            resolved_setup,
            setup_dir,
        )
        setup_dir = resolved_setup
    lc_cfg = landcover_cfg or resolve_landcover_mask(setup_dir, project_dir)

    start, end = step_start_end(step_dir)

    return compute_step_daily_series_for_all_members(
        step_dir=step_dir,
        aoi_path=aoi_path,
        start=start,
        end=end,
        csv_name="point_scf_roi.csv",
        worker=_compute_member_scf_for_step_worker,
        ensemble="prior",
        include_open_loop=True,
        max_workers=max_workers,
        overwrite=overwrite,
        worker_kwargs={
            "setup_dir": str(setup_dir),
            "project_dir": str(project_dir),
            "landcover_cfg": serialize_landcover_mask_config(lc_cfg),
        },
    )


def cli_main(argv: list[str] | None = None) -> int:
    """CLI for computing model SCF per member/date.

    Examples
    --------
    oa-da-model-scf \
      --setup-dir C:/.../examples/test-project \
      --project-dir C:/.../examples/test-project/projects/project_2022_2023 \
      --member-results C:/.../member_001/results \
      --aoi examples/test-project/env/GMBA_Inventory_L8_15422.gpkg \
      --date 2017-12-10
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="oa-da-model-scf",
        description=(
            "Compute model-derived Snow Cover Fraction (SCF) from openAMUNDSEN "
            "daily outputs (HS/SWE) within an AOI for one member/date using the "
            "project-level H(x) configuration."
        ),
    )
    parser.add_argument("--setup-dir", type=Path, required=True, help="Setup root containing setup YAML")
    parser.add_argument("--project-dir", type=Path, help="Project directory (auto-inferred from --member-results when omitted)")
    parser.add_argument("--member-results", type=Path, required=True, help="Path to member results directory")
    parser.add_argument("--aoi", "--roi", dest="aoi", type=Path, required=True, help="Path to ROI vector file")
    parser.add_argument("--date", type=str, required=True, help="Date in YYYY-MM-DD")
    parser.add_argument("--output", type=Path, default=None, help="Optional output CSV path")
    parser.add_argument("--region-id-field", type=str, default="region_id", help="AOI field name for region_id")
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level (INFO, DEBUG, ...)")

    args = parser.parse_args(argv)

    # Configure logging
    configure_cli_logger(args.log_level)

    # Parse date
    try:
        dt = datetime.strptime(args.date, "%Y-%m-%d")
    except Exception:
        logger.error(f"Invalid --date format (expected YYYY-MM-DD): {args.date}")
        return 2

    try:
        project_dir = Path(args.project_dir) if args.project_dir is not None else infer_project_dir(Path(args.member_results))
        resolved_setup = infer_setup_dir_from_project(project_dir)
        if resolved_setup.resolve() != Path(args.setup_dir).resolve():
            logger.warning(
                "Project {} belongs to setup {}; overriding provided setup {}",
                project_dir,
                resolved_setup,
                args.setup_dir,
            )
        setup_dir = resolved_setup
        method, variable, prm = load_hofx_from_project(project_dir)
        lc_cfg = resolve_landcover_mask(setup_dir, project_dir)
    except Exception as e:
        logger.error("Failed to read configuration: {}", e)
        return 2

    # Compute SCF
    try:
        out = compute_model_scf(
            setup_dir=setup_dir,
            project_dir=project_dir,
            results_dir=Path(args.member_results),
            aoi_path=Path(args.aoi),
            landcover_cfg=lc_cfg,
            date=dt,
            variable=variable,  # type: ignore[arg-type]
            method=("logistic" if method == "logistic" else "depth_threshold"),  # type: ignore[arg-type]
            params=prm,
        )
    except Exception as e:
        logger.error(f"Model SCF computation failed: {e}")
        return 1

    # Attempt to extract region_id for reporting (optional)
    region_id = None
    try:
        gdf = gpd.read_file(args.aoi)
        if len(gdf) == 1 and args.region_id_field in gdf.columns:
            region_id = str(gdf.iloc[0][args.region_id_field])
    except Exception:
        pass

    # Prepare CSV
    df = pd.DataFrame({
        "date": [out["date"]],
        "member_id": [out["member_id"]],
        "region_id": [region_id if region_id is not None else ""],
        "variable": [out["variable"]],
        "method": [out["method"]],
        "h0": [out["h0"]],
        "k": [out["k"]],
        "n_valid": [out["n_valid"]],
        "scf_model": [round(out["scf"], 4)],
        "raster": [out["raster"]],
    })

    # Output path default: <member_results>/model_scf_YYYYMMDD.csv
    out_csv = args.output
    if out_csv is None:
        out_csv = Path(args.member_results) / f"model_scf_{dt.strftime('%Y%m%d')}.csv"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    logger.info(
        "MODEL_SCF | raster={} member={} region={} var={} method={} h0={} k={} valid={} scf={:.3f} -> {}".format(
            out["raster"], out["member_id"], region_id if region_id else "", out["variable"], out["method"], out["h0"], out["k"], out["n_valid"], out["scf"], out_csv.name
        )
    )
    return 0


def cli_project_daily(argv: list[str] | None = None) -> int:
    """CLI: compute daily model SCF for all members and steps in a project.

    Example
    -------
    oa-da-model-scf-project-daily \\
      --setup-dir C:/.../examples/test-project \\
      --project-dir C:/.../examples/test-project/projects/project_2022_2023 \\
      --aoi C:/.../env/GMBA_Inventory_L8_15422.gpkg \\
      --max-workers 8
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="oa-da-model-scf-project-daily",
        description=(
            "Compute daily model SCF (AOI-mean) for all prior members in each "
            "step of a project, writing point_scf_roi.csv per member."
        ),
    )
    parser.add_argument("--setup-dir", type=Path, required=True, help="Setup root containing setup YAML")
    parser.add_argument("--project-dir", type=Path, required=True, help="Project directory containing steps/step_*")
    parser.add_argument("--aoi", "--roi", dest="aoi", type=Path, required=True, help="Single-feature ROI vector (same as used by assimilation)")
    parser.add_argument("--max-workers", type=int, default=4, help="Max parallel workers per step")
    parser.add_argument("--overwrite", action="store_true", help="Recompute SCF even if point_scf_roi.csv exists")
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level (INFO, DEBUG, ...)")

    args = parser.parse_args(argv)

    # Configure logging
    configure_cli_logger(args.log_level)

    project_dir = Path(args.project_dir)
    setup_dir = Path(args.setup_dir)
    resolved_setup = infer_setup_dir_from_project(project_dir)
    if resolved_setup.resolve() != setup_dir.resolve():
        logger.warning(
            "Project {} belongs to setup {}; overriding provided setup {}",
            project_dir,
            resolved_setup,
            setup_dir,
        )
        setup_dir = resolved_setup
    steps = list_step_dirs(project_dir)
    if not steps:
        logger.error("No step directories found under {}", project_dir)
        return 1

    logger.info("Computing daily model SCF for project: {} ({} step(s))", project_dir.name, len(steps))
    for step in steps:
        try:
            compute_step_scf_daily_for_all_members(
                setup_dir=setup_dir,
                project_dir=project_dir,
                step_dir=step,
                aoi_path=Path(args.aoi),
                max_workers=int(args.max_workers or 4),
                overwrite=bool(args.overwrite),
            )
        except Exception as exc:
            logger.error("SCF daily computation failed for step {}: {}", step.name, exc)
            return 2
    logger.info("Project-wide model SCF daily computation complete for {}", project_dir)
    return 0


if __name__ == "__main__":
    sys.exit(cli_main())
