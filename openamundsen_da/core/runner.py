"""
openamundsen_da.core.runner

Purpose
- Execute a single ensemble member in an isolated worker process.
- Prepare the environment, build the merged openAMUNDSEN configuration,
  run initialize() and run(), and persist a small manifest and logs.

Key Behaviors
- Redirects stderr to a per-member log file so child logs donâ€™t flood the parent console.
- Applies numeric thread defaults (1 thread per process) for BLAS/NumExpr.
- Writes a manifest JSON with status, timing, and errors for post-mortem.
"""

from __future__ import annotations
import gzip
import json
import os
import pickle
import sys
import tempfile
import time
import rasterio.transform as rt
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
from rasterio.transform import guard_transform

from loguru import logger
from openamundsen_da.core.env import apply_numeric_thread_defaults, _read_yaml_file
from openamundsen_da.core.constants import (
    MEMBER_MANIFEST,
    MEMBER_LOG_REL,
    LOGURU_FORMAT,
    DA_BLOCK,
    RESTART_BLOCK,
    RESTART_STATE_PATTERN,
    STATE_DEFAULT_NAME,
    STATE_POINTER_JSON,
)
from openamundsen_da.util.atomic import durable_replace
from openamundsen_da.manifests import file_inventory, recursive_files, write_manifest_atomic
from openamundsen_da.util.storage_admission import (
    StorageAccountingSummary,
    accounting_summary_delta,
    accounting_summary_from_inventory,
    reused_accounting_summary,
)
from openamundsen.model import OpenAmundsen

from openamundsen_da.core.config import load_merged_config
from openamundsen_da.io.paths import (
    default_results_dir,
    find_setup_yaml,
    find_project_yaml,
    find_step_yaml,
    list_steps_sorted,
    member_run_manifest_path,
    meteo_dir_for_member,
    state_pointer_path,
)
from openamundsen_da.util.restart_state import restore_terrain_restart, validate_restart_state
from openamundsen_da.core.terrain_forcing import TerrainForcingModel
from openamundsen_da.terrain_units import read_terrain_unit_grid

@dataclass
class MemberRunResult:
    member_name: str
    status: str            # "success" | "skipped" | "failed"
    results_dir: str
    duration_seconds: float
    error: Optional[str] = None
    storage_accounting: Optional[dict[str, Any]] = None


def _patch_pandas_inferred_freq() -> None:
    """Ensure pandas.Index has inferred_freq attribute for OA meteo code."""
    try:
        import pandas as pd
        from pandas import infer_freq
    except Exception:
        return

    idx_cls = pd.Index

    # If already present, do nothing.
    if hasattr(idx_cls, "inferred_freq"):
        return

    def _inferred_freq(self):
        try:
            return infer_freq(self)
        except Exception:
            return None

    idx_cls.inferred_freq = property(_inferred_freq)


def _patch_rasterio_transform() -> None:
    """Guard rasterio.transform helpers against non-affine transforms.

    Keeps behavior identical to rasterio for unsupported cases but avoids
    errors for simple, common affine cases used by OA.
    """
    import numpy as np

    if getattr(rt.xy, "__oa_da_patched__", False):
        return

    orig_xy = rt.xy
    orig_rowcol = rt.rowcol

    def _supports(transform) -> bool:
        transform = guard_transform(transform)
        return transform.b == 0 and transform.d == 0

    def _offset_values(offset):
        if isinstance(offset, str):
            return {
                "center": (0.5, 0.5),
                "ul": (0.0, 0.0),
                "ur": (0.0, 1.0),
                "ll": (1.0, 0.0),
                "lr": (1.0, 1.0),
            }.get(offset)
        try:
            r, c = offset
            return float(r), float(c)
        except Exception:
            return None

    def safe_xy(transform, rows, cols, zs=None, offset="center", **kwargs):
        if kwargs or not _supports(transform):
            return orig_xy(transform, rows, cols, zs=zs, offset=offset, **kwargs)
        transform = guard_transform(transform)
        offs = _offset_values(offset)
        if offs is None:
            return orig_xy(transform, rows, cols, zs=zs, offset=offset)
        dr, dc = offs
        rows_arr = np.asarray(rows, dtype=float)
        cols_arr = np.asarray(cols, dtype=float)
        rows_arr, cols_arr = np.broadcast_arrays(rows_arr, cols_arr)
        xs = transform.c + (cols_arr + dc) * transform.a + (rows_arr + dr) * transform.b
        ys = transform.f + (cols_arr + dc) * transform.d + (rows_arr + dr) * transform.e
        if xs.shape == ():
            return xs.item(), ys.item()
        return xs, ys

    def safe_rowcol(transform, xs, ys, zs=None, op=None, **kwargs):
        if kwargs or not _supports(transform):
            return orig_rowcol(transform, xs, ys, zs=zs, op=op, **kwargs)
        transform = guard_transform(transform)
        xs_arr = np.asarray(xs, dtype=float)
        ys_arr = np.asarray(ys, dtype=float)
        inv = ~transform
        cols = inv.c + xs_arr * inv.a + ys_arr * inv.b
        rows = inv.f + xs_arr * inv.d + ys_arr * inv.e
        if op is None:
            rounder = np.floor
        elif callable(op):
            rounder = op
        elif isinstance(op, str):
            mapping = {"floor": np.floor, "ceil": np.ceil, "round": np.round}
            if op not in mapping:
                return orig_rowcol(transform, xs, ys, zs=zs, op=op, **kwargs)
            rounder = mapping[op]
        else:
            return orig_rowcol(transform, xs, ys, zs=zs, op=op, **kwargs)
        rows = rounder(rows)
        cols = rounder(cols)
        if rows.shape == ():
            return int(rows.item()), int(cols.item())
        return rows.astype(int), cols.astype(int)

    safe_xy.__oa_da_patched__ = True
    safe_rowcol.__oa_da_patched__ = True
    rt.xy = safe_xy
    rt.rowcol = safe_rowcol


def _patch_linear_fit() -> None:
    """Replace a fragile linear fit with a robust, dependency-free variant."""
    import numpy as np
    from openamundsen.meteo import interpolation as oa_interp

    if getattr(oa_interp._linear_fit, "__oa_da_patched__", False):
        return

    def safe_linear_fit(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.size < 2:
            return 0.0, 0.0
        x_mean = x.mean()
        y_mean = y.mean()
        denom = np.sum((x - x_mean) ** 2)
        slope = 0.0 if denom == 0 else np.sum((x - x_mean) * (y - y_mean)) / denom
        intercept = y_mean - slope * x_mean
        if not np.isfinite(slope):
            slope = 0.0
        if not np.isfinite(intercept):
            intercept = y_mean
        return float(slope), float(intercept)

    safe_linear_fit.__oa_da_patched__ = True
    oa_interp._linear_fit = safe_linear_fit

def _write_manifest(path: Path, manifest: Dict[str, Any]) -> None:
    """Crash-durably replace the per-member run manifest JSON."""
    manifest_path = path if path.name == MEMBER_MANIFEST else path / MEMBER_MANIFEST
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_manifest_atomic(manifest_path, manifest)


def _is_successful_run(manifest_path: Path) -> bool:
    """Return True if member_run.json exists and reports status='success'."""
    if not manifest_path.is_file():
        return False
    try:
        with manifest_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return str(data.get("status", "")).lower() == "success"
    except Exception:
        # Corrupt or unreadable manifest -> treat as not successfully completed.
        return False


def _member_storage_accounting(
    results_dir: Path,
    *,
    project_dir: Path,
    member_dir: Path,
    step_name: str,
    log_file: Path | None = None,
) -> dict[str, Any]:
    """Return producer-owned byte counts for one completed member run."""
    files = recursive_files(results_dir)
    manifest_path = member_run_manifest_path(member_dir)
    if manifest_path.is_file():
        files.append(manifest_path)
    if log_file is not None and log_file.is_file():
        files.append(log_file)
    inventory = file_inventory(root=project_dir, files=files)
    return accounting_summary_from_inventory(
        completed_step=step_name,
        inventory=inventory,
        source="member_runner",
    ).as_dict()

def run_member(
    project_dir: Path | str,
    setup_dir: Path | str,
    step_dir: Path | str,
    member_dir: Path | str,
    *,
    results_dir: Optional[Path | str] = None,
    overwrite: bool = False,
    log_level: Optional[str] = None,
    state_pattern: Optional[str] = None,
) -> MemberRunResult:
    # Step 1: Constrain numeric library threads (one per worker)
    apply_numeric_thread_defaults()

    # Make pandas.Index.inferred_freq available for openAMUNDSEN
    _patch_pandas_inferred_freq()

    # Step 2: Apply light runtime patches
    _patch_rasterio_transform()
    _patch_linear_fit()

    # Step 3: Normalize inputs to Path objects
    member_dir = Path(member_dir)
    project_dir = Path(project_dir)
    setup_dir  = Path(setup_dir)
    step_dir    = Path(step_dir)

    member_name = member_dir.name
    # Step 4: Resolve YAMLs and member directories
    setup_yaml = find_setup_yaml(setup_dir)
    project_yaml = find_project_yaml(project_dir)
    step_yaml = find_step_yaml(step_dir)
    meteo_dir = meteo_dir_for_member(member_dir)
    results_dir = Path(results_dir) if results_dir is not None else default_results_dir(member_dir)
    manifest_path = member_run_manifest_path(member_dir)

    # Step 5: Redirect stderr/logging to a per-member log file
    # Use a dedicated logs/ folder under the member directory to not
    # interfere with results existence checks.
    log_dir = member_dir / MEMBER_LOG_REL[0]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / MEMBER_LOG_REL[1]
    old_stderr = sys.stderr
    log_handle = log_file.open("a", encoding="utf-8")
    sys.stderr = log_handle
    try:
        logger.remove()
        logger.add(sys.stderr, level=(log_level or "INFO"), colorize=True, format=LOGURU_FORMAT)
    except Exception:
        # If Loguru reconfiguration fails, continue with default stderr
        pass

    # Step 6: Change to setup root (OA expects relative paths from here)
    os.chdir(setup_dir)

    # Step 7: Skip only if a previous run is clearly completed and overwrite is not requested.
    # Rationale: prior_forcing may create empty results/ dirs and manifests start as
    # 'starting'; we only trust status='success' as a signal to skip.
    if results_dir.exists() and _is_successful_run(manifest_path) and not overwrite:
        logger.info(f"[{member_name}] Results already exist -> skipping (use --overwrite to rerun)")
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            storage_accounting = existing.get("storage_accounting")
        except (OSError, json.JSONDecodeError):
            storage_accounting = None
        if not isinstance(storage_accounting, dict):
            storage_accounting = _member_storage_accounting(
                results_dir,
                project_dir=project_dir,
                member_dir=member_dir,
                step_name=step_dir.name,
                log_file=log_file,
            )
        storage_accounting = reused_accounting_summary(
            StorageAccountingSummary.from_dict(storage_accounting),
            source="member_runner_reused",
        ).as_dict()
        return MemberRunResult(
            member_name,
            "skipped",
            str(results_dir),
            0.0,
            None,
            storage_accounting,
        )

    before_accounting = StorageAccountingSummary.from_dict(
        _member_storage_accounting(
            results_dir,
            project_dir=project_dir,
            member_dir=member_dir,
            step_name=step_dir.name,
            log_file=log_file,
        )
    )

    # Step 8: Initialize manifest and timing
    start = time.time()
    manifest: Dict[str, Any] = {
        "member": member_name,
        "status": "starting",
        "setup_yaml": str(setup_yaml),
        "project_yaml": str(project_yaml),
        "step_yaml": str(step_yaml),
        "meteo_dir": str(meteo_dir),
        "results_dir": str(results_dir),
        "pid": os.getpid(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _write_manifest(manifest_path, manifest)

    # Step 9: Build merged OA config and run the model
    try:
        # Resolve restart behavior (opinionated and strict):
        # - step_00*: always cold start; always dump state
        # - later steps: always warm start; always dump state
        # Setup flags are ignored to avoid ambiguity.
        cfg_yaml = _read_yaml_file(project_yaml)
        da_cfg = (cfg_yaml.get(DA_BLOCK) or {}) if isinstance(cfg_yaml, dict) else {}
        rs_cfg = (da_cfg.get(RESTART_BLOCK) or {}) if isinstance(da_cfg, dict) else {}
        step_name = step_dir.name
        is_first_step = str(step_name).startswith("step_00")
        if is_first_step:
            do_restart = False
            do_dump = True
            patt = (state_pattern if state_pattern is not None else (rs_cfg.get(RESTART_STATE_PATTERN) or STATE_DEFAULT_NAME))
        else:
            do_restart = True
            do_dump = True
            patt = (state_pattern if state_pattern is not None else (rs_cfg.get(RESTART_STATE_PATTERN) or STATE_DEFAULT_NAME))

        cfg = load_merged_config(
            setup_yaml, project_yaml, step_yaml,
            member_meteo_dir=meteo_dir,
            results_dir=results_dir,
            log_level=log_level,
        )

        results_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"[{member_name}] Initializing model")
        local = da_cfg.get("spatial_mode") == "semi_distributed" and member_name != "open_loop"
        model = TerrainForcingModel(cfg) if local else OpenAmundsen(cfg)
        model.initialize()
        if local:
            unit_grid = read_terrain_unit_grid(project_dir)
            model.set_unit_forcing(unit_grid, member_dir)
        # Warm start (strict for steps >= 01): copy state via member-root pointer
        if do_restart:
            state_file = _resolve_state_file(results_dir)
            if state_file is None:
                raise RuntimeError(f"Warm start required but state pointer missing/invalid under {results_dir.parent}")
            if local:
                restore_terrain_restart(model, unit_grid, state_pointer_path(member_dir), state_file)
            else:
                _copy_state_vars_from_init_file(state_file, model)
            logger.info(f"[{member_name}] Loaded state from {state_file}")
        logger.info(f"[{member_name}] Running model")
        model.run()
        # A successor cannot be propagated unless this checkpoint exists and is
        # readable. The final step still attempts a dump for compatibility, but
        # its failure does not invalidate otherwise complete scientific output.
        if do_dump:
            out_name = _state_output_name(patt)
            if _save_state_dump(
                model,
                results_dir / out_name,
                required=_step_has_successor(project_dir, step_dir),
                member_name=member_name,
            ):
                logger.info(f"[{member_name}] Saved state to {out_name}")

        dur = time.time() - start
        manifest.update({
            "status": "success",
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_seconds": dur,
        })
        _write_manifest(manifest_path, manifest)
        log_handle.flush()
        # The manifest records its own producer summary. Iterate the tiny JSON
        # write to a stable size so the returned high-water also includes that
        # authoritative manifest and the flushed member log.
        storage_accounting: dict[str, Any] = {}
        for _ in range(4):
            updated = accounting_summary_delta(
                before=before_accounting,
                after=StorageAccountingSummary.from_dict(
                    _member_storage_accounting(
                        results_dir,
                        project_dir=project_dir,
                        member_dir=member_dir,
                        step_name=step_dir.name,
                        log_file=log_file,
                    )
                ),
                source="member_runner",
            ).as_dict()
            if updated == storage_accounting:
                break
            storage_accounting = updated
            manifest["storage_accounting"] = storage_accounting
            _write_manifest(manifest_path, manifest)
        return MemberRunResult(
            member_name,
            "success",
            str(results_dir),
            dur,
            None,
            storage_accounting,
        )

    except Exception as e:
        dur = time.time() - start
        manifest.update({
            "status": "failed",
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_seconds": dur,
            "error": repr(e),
        })
        _write_manifest(manifest_path, manifest)
        logger.exception(f"[{member_name}] Failed with error: {e}")
        return MemberRunResult(member_name, "failed", str(results_dir), dur, repr(e))
    finally:
        # Step 10: Restore stderr and close log file
        try:
            logger.remove()
        except Exception:
            pass
        sys.stderr = old_stderr
        try:
            log_handle.close()
        except Exception:
            pass


# ---- Warm start helpers -----------------------------------------------------

def _state_output_name(pattern: str) -> str:
    # Use explicit filename if no wildcards; else fall back to default name
    return STATE_DEFAULT_NAME if any(ch in str(pattern) for ch in "*?[]") else str(pattern)


def _step_has_successor(project_dir: Path, step_dir: Path) -> bool:
    """Return whether ``step_dir`` is followed by another prepared step."""
    current = Path(step_dir).resolve()
    steps = [path.resolve() for path in list_steps_sorted(project_dir)]
    try:
        return steps.index(current) < len(steps) - 1
    except ValueError as exc:
        raise RuntimeError(f"Current step is not part of the prepared project: {step_dir}") from exc


def _save_state_dump(
    model,
    filename: Path,
    *,
    required: bool,
    member_name: str,
) -> bool:
    """Persist a checkpoint, making failure fatal when a successor needs it."""
    try:
        _dump_init_data(model, filename)
    except Exception as exc:
        if required:
            raise RuntimeError(
                f"Required successor checkpoint could not be saved for {member_name}: {exc}"
            ) from exc
        logger.warning(f"[{member_name}] Could not save final-step state ({exc})")
        return False
    return True


def _resolve_state_file(results_dir: Path) -> Path | None:
    """Resolve restart state from the layout-owned pointer."""
    def _find_setup_dir(p: Path) -> Path | None:
        for parent in p.parents:
            try:
                _ = find_setup_yaml(parent)
                return parent
            except Exception:
                continue
        return None

    def _remap_to_local_setup(target: Path, setup_dir: Path) -> Path | None:
        try:
            parts = list(target.parts)
        except Exception:
            return None
        if setup_dir.name in parts:
            idx = parts.index(setup_dir.name)
            suffix = parts[idx + 1 :]
            cand = setup_dir.joinpath(*suffix)
            if cand.exists() and cand.is_file():
                return cand
        if "projects" in parts:
            idx = parts.index("projects")
            cand = setup_dir.joinpath(*parts[idx:])
            if cand.exists() and cand.is_file():
                return cand
        return None

    try:
        import json
        pointers = (
            results_dir / STATE_POINTER_JSON,
            results_dir.parent / STATE_POINTER_JSON,
        )
        root_ptr = next((path for path in pointers if path.is_file()), None)
        if root_ptr is None:
            return None
        d = json.loads(root_ptr.read_text(encoding="utf-8")) or {}
        target = d.get("path") or d.get("state_path")
        if not target:
            return None
        q = Path(target)
        if not q.is_absolute():
            q = (root_ptr.parent / q).resolve()
        if q.exists() and q.is_file():
            return q
        if q.is_absolute():
            setup_dir = _find_setup_dir(results_dir)
            if setup_dir is not None:
                remapped = _remap_to_local_setup(q, setup_dir)
                if remapped is not None:
                    return remapped
    except Exception:
        return None
    return None


def _copy_state_vars_from_init_file(filename: Path, dst_model) -> None:
    import gzip
    import pickle

    with gzip.open(filename, "rb") as f:
        d = pickle.load(f)
    for category in dst_model.state.categories:
        for var_name in dst_model.state[category]._meta.keys():
            try:
                var_data = d[category][var_name]
            except KeyError:
                continue
            dst_model.state[category][var_name][:] = var_data


def _dump_init_data(model, filename: Path) -> None:
    init_data = {}
    for category in model.state.categories:
        init_data[category] = {}
        for var_name in model.state[category]._meta.keys():
            var_data = model.state[category][var_name]
            init_data[category][var_name] = var_data
    filename.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=filename.parent,
        prefix=f".{filename.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with gzip.open(temp_path, "wb") as f:
            pickle.dump(init_data, f)
        validate_restart_state(temp_path)
        durable_replace(temp_path, filename)
    finally:
        temp_path.unlink(missing_ok=True)
