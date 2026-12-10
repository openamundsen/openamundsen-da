"""Small supported Python interface for single-domain workflows."""

from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from openamundsen_da.benchmark.pipeline import project_benchmark_enabled
from openamundsen_da.configuration import ProjectConfiguration, load_project_configuration
from openamundsen_da.core.forcing_persistence import uses_evolving_forcing
from openamundsen_da.core.terrain_forcing import FORCING_FILENAME, walk_forcing_files
from openamundsen_da.exceptions import (
    LowDiskSpaceError,
    ProjectCleanupError,
    ProjectPreparationError,
    ProjectRenderError,
    ProjectRunError,
)
from openamundsen_da.manifests import (
    file_inventory,
    inventory_digest,
    load_manifest,
    project_run_manifest_path,
    project_scientific_input_inventory,
    recursive_files,
    workflow_manifest_path,
    write_manifest_atomic,
)
from openamundsen_da.io.paths import (
    default_results_dir,
    list_member_dirs,
    list_steps_sorted,
    member_run_manifest_path,
    open_loop_dir,
    member_dir_for_index,
)
from openamundsen_da.methods.pf.terrain_analysis import terrain_analysis_paths
from openamundsen_da.methods.pf.weights import prior_weight_paths
from openamundsen_da.methods.viz.reports import build_project_collection_pdf
from openamundsen_da.observer.satellite_scf import generate_project_from_summary as prepare_scf_observations
from openamundsen_da.observer.satellite_wet_snow_s1 import (
    generate_project_from_summary as prepare_wet_snow_observations,
)
from openamundsen_da.pipeline.cleanup import clean_project_artifacts
from openamundsen_da.pipeline.project_skeleton import create_project_skeleton
from openamundsen_da.pipeline.rendering import render_completion_manifest_path, render_required_project_outputs
from openamundsen_da.planner.validation import reviewed_schedule
from openamundsen_da.results import CleanupResult, PreparationResult, RenderResult, RunResult, WorkflowStatus
from openamundsen_da.terrain_units import (
    prepare_terrain_units,
    terrain_input_inventory,
    terrain_unit_config,
    terrain_unit_paths,
)
from openamundsen_da.util.perf_monitor import PerfMonitorConfig, capture_perf_snapshot
from openamundsen_da.util.retention import validate_retained_consumers
from openamundsen_da.util.verification_times import verification_consumers


PREPARATION_SCHEMA_VERSION = 2
RUN_INPUT_SCHEMA_VERSION = 2


def _setup_path(config: ProjectConfiguration, raw: object) -> Path:
    return (config.setup_dir / str(raw)).resolve()


def _preparation_inputs(config: ProjectConfiguration) -> tuple[list[dict], str]:
    files = [config.setup_yaml, config.project_yaml, *config.planner_inputs]
    obs = config.project.get("obs")
    if isinstance(obs, dict):
        for section_name, section in obs.items():
            if not isinstance(section, dict):
                continue
            for key in ("summary_csv", "wet_snow_line_diagnostics_csv", "acquisition_manifest"):
                if section.get(key):
                    files.extend(recursive_files(_setup_path(config, section[key])))
            if section.get("dir") and section_name == "stations":
                files.extend(recursive_files(_setup_path(config, section["dir"])))
    inventory = file_inventory(root=config.setup_dir, files=files)
    if "terrain_units" in config.project["data_assimilation"]:
        inventory.extend(terrain_input_inventory(config.setup_dir))
    return inventory, inventory_digest(inventory)


def _configured_roi_grid_paths(config: ProjectConfiguration) -> set[Path]:
    domain = str(config.setup.get("domain", "")).strip()
    resolution_raw = config.setup.get("resolution")
    input_data = config.setup.get("input_data")
    grids = input_data.get("grids") if isinstance(input_data, dict) else None
    if not domain or resolution_raw is None or not isinstance(grids, dict) or not grids.get("dir"):
        return set()
    try:
        resolution_float = float(resolution_raw)
    except (TypeError, ValueError):
        resolution = str(resolution_raw).strip()
    else:
        resolution = str(int(resolution_float)) if resolution_float.is_integer() else str(resolution_raw).strip()
    base = _setup_path(config, grids["dir"]) / f"roi_{domain}_{resolution}"
    return {base.with_suffix(".asc"), base.with_suffix(".prj")}


def _preparation_output_files(config: ProjectConfiguration) -> list[Path]:
    steps_dir = config.project_dir / "steps"
    files = [*sorted(steps_dir.glob("step_*/*.yml")), *sorted(steps_dir.glob("step_*/obs/*.csv"))]
    files.extend(path for path in sorted(_configured_roi_grid_paths(config)) if path.is_file())
    return files


def _validate_preparation_outputs(config: ProjectConfiguration, manifest: dict) -> list[Path]:
    if manifest.get("preparation_schema_version") != PREPARATION_SCHEMA_VERSION:
        raise ProjectRunError(
            "Unsupported preparation manifest contract; rerun preparation with overwrite enabled"
        )
    recorded = manifest.get("outputs")
    if not isinstance(recorded, list) or not isinstance(manifest.get("output_digest"), str):
        raise ProjectRunError("Preparation manifest is missing its output inventory")
    paths = [config.setup_dir / str(entry.get("path", "")) for entry in recorded if isinstance(entry, dict)]
    current = file_inventory(root=config.setup_dir, files=paths)
    if inventory_digest(current) != manifest["output_digest"]:
        raise ProjectRunError("Preparation outputs differ from the completed preparation manifest")
    return paths


def prepare_project(project_dir: str | Path, *, overwrite: bool = False) -> PreparationResult:
    """Create deterministic steps and map configured observation summaries."""
    config = load_project_configuration(project_dir)
    if str(config.project["run_mode"]).lower() != "single":
        raise ProjectPreparationError(
            "prepare_project supports run_mode: single; use the subdomains command tree for subdomain projects"
        )
    manifest_path = workflow_manifest_path(config.project_dir, "preparation")
    inventory, digest = _preparation_inputs(config)
    existing = load_manifest(manifest_path)
    existing_steps = sorted((config.project_dir / "steps").glob("step_*"))
    if existing is not None and existing.get("status") == "success" and not overwrite:
        if existing.get("preparation_schema_version") != PREPARATION_SCHEMA_VERSION:
            raise ProjectPreparationError(
                "Unsupported preparation manifest contract; rerun with overwrite=True"
            )
        if existing.get("input_digest") != digest:
            raise ProjectPreparationError(
                f"Preparation inputs differ from completed manifest {manifest_path}; rerun with overwrite=True"
            )
        recorded_outputs = existing.get("outputs")
        output_paths = [
            config.setup_dir / str(entry.get("path", ""))
            for entry in recorded_outputs
            if isinstance(entry, dict)
        ] if isinstance(recorded_outputs, list) else []
        current_outputs = file_inventory(root=config.setup_dir, files=output_paths)
        if inventory_digest(current_outputs) != existing.get("output_digest"):
            raise ProjectPreparationError(
                f"Preparation outputs differ from completed manifest {manifest_path}; rerun with overwrite=True"
            )
        obs_paths = tuple(
            (config.project_dir / path).resolve()
            for path in existing.get("observation_paths", [])
        )
        return PreparationResult(
            setup_dir=config.setup_dir,
            project_dir=config.project_dir,
            status=WorkflowStatus.REUSED,
            step_dirs=tuple(path.resolve() for path in existing_steps),
            observation_paths=obs_paths,
            manifest_path=manifest_path.resolve(),
        )
    if existing_steps and not overwrite:
        raise ProjectPreparationError(
            f"Project steps exist without a matching completed preparation manifest: {config.project_dir / 'steps'}"
        )
    run_manifest = load_manifest(project_run_manifest_path(config.project_dir))
    if overwrite and run_manifest is not None and run_manifest.get("status") == "success":
        raise ProjectPreparationError(
            f"Completed project is immutable and cannot be prepared again: {project_run_manifest_path(config.project_dir)}"
        )

    manifest = {
        "operation": "prepare-project",
        "preparation_schema_version": PREPARATION_SCHEMA_VERSION,
        "status": "running",
        "input_digest": digest,
        "inputs": inventory,
    }
    if config.project["data_assimilation"].get("method") == "ensemble_open_loop":
        manifest["method"] = "ensemble_open_loop"
    if reviewed_schedule(config.project["data_assimilation"]):
        manifest["reviewed_events"] = config.project["data_assimilation"]["assimilation_events"]
    write_manifest_atomic(manifest_path, manifest)
    try:
        if overwrite and (config.project_dir / "steps").is_dir():
            shutil.rmtree(config.project_dir / "steps")
        create_project_skeleton(config.setup_dir, config.project_dir, overwrite=overwrite)
        da = config.project["data_assimilation"]
        terrain_config = terrain_unit_config(da)
        terrain_outputs = ()
        if terrain_config is not None:
            terrain_outputs = prepare_terrain_units(config.setup_dir, config.project_dir, terrain_config)
            manifest["terrain_units"] = [path.relative_to(config.project_dir).as_posix() for path in terrain_outputs]
        elif overwrite and existing and existing.get("terrain_units"):
            for path in (*terrain_unit_paths(config.project_dir), config.project_dir / "results/maps/terrain_units.png"):
                path.unlink(missing_ok=True)
        events = da.get("assimilation_events", [])
        variables = {str(event["variable"]).lower() for event in events}
        obs = config.project.get("obs", {})
        if "scf" in variables:
            section = obs["snowcover"]
            prepare_scf_observations(
                config.project_dir,
                _setup_path(config, section["summary_csv"]),
                product=str(section["product_tag"]),
                overwrite=overwrite,
            )
        if variables & {"wet_snow", "wet_snow_line"}:
            section = obs["wetsnow"]
            prepare_wet_snow_observations(
                config.project_dir,
                _setup_path(config, section["summary_csv"]),
                product=str(section["product_tag"]),
                overwrite=overwrite,
            )
        step_dirs = tuple(path.resolve() for path in sorted((config.project_dir / "steps").glob("step_*")))
        observation_paths = tuple(
            path.resolve()
            for step in step_dirs
            for path in sorted((step / "obs").glob("*.csv"))
        )
        output_inventory = file_inventory(
            root=config.setup_dir, files=[*_preparation_output_files(config), *terrain_outputs],
        )
        manifest.update(
            {
                "status": "success",
                "step_dirs": [path.relative_to(config.project_dir).as_posix() for path in step_dirs],
                "observation_paths": [
                    path.relative_to(config.project_dir).as_posix() for path in observation_paths
                ],
                "outputs": output_inventory,
                "output_digest": inventory_digest(output_inventory),
            }
        )
        write_manifest_atomic(manifest_path, manifest)
    except BaseException as exc:
        manifest.update(
            {
                "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                "error": str(exc),
            }
        )
        write_manifest_atomic(manifest_path, manifest)
        if isinstance(exc, KeyboardInterrupt):
            raise
        if isinstance(exc, ProjectPreparationError):
            raise
        raise ProjectPreparationError(f"Project preparation failed: {exc}") from exc
    return PreparationResult(
        setup_dir=config.setup_dir,
        project_dir=config.project_dir,
        status=WorkflowStatus.COMPLETED,
        step_dirs=step_dirs,
        observation_paths=observation_paths,
        manifest_path=manifest_path.resolve(),
    )


def render_project(project_dir: str | Path, *, max_workers: int | None = None) -> RenderResult:
    """Regenerate configured plots, maps, optical update scores and the project report."""
    config = load_project_configuration(project_dir)
    try:
        if config.project["data_assimilation"].get("method") == "particle_batch_smoother":
            from openamundsen_da.pipeline.batch_smoother import render_batch_project

            return render_batch_project(config.project_dir)
        benchmark = config.project["data_assimilation"].get("benchmark") or {}
        if "optical_reference" in benchmark:
            from openamundsen_da.benchmark.optical_reference import parse_optical_reference
            from openamundsen_da.benchmark.optical_scores import write_optical_update_scores
            from openamundsen_da.benchmark.pipeline import load_benchmark_config
            from openamundsen_da.methods.viz.maps.data import is_top_level_subdomain_project

            if not is_top_level_subdomain_project(config.project_dir):
                settings = parse_optical_reference(benchmark)
                write_optical_update_scores(
                    setup_dir=config.setup_dir, project_dir=config.project_dir,
                    results_dir=load_benchmark_config(config.project_dir).output_dir,
                    settings=settings, reuse_retained=True,
                )
        return render_required_project_outputs(config.project_dir, max_workers=max_workers)
    except Exception as exc:
        if isinstance(exc, ProjectRenderError):
            raise
        raise ProjectRenderError(f"Project rendering failed: {exc}") from exc


def clean_project(project_dir: str | Path, *, apply: bool = False) -> CleanupResult:
    """Preview or apply safe cleanup of package-owned restart artifacts."""
    config = load_project_configuration(project_dir)
    if str(config.project["run_mode"]).lower() != "single":
        raise ProjectCleanupError(
            "clean_project supports run_mode: single; subdomain cleanup is finalized after merge and rendering"
        )
    try:
        return clean_project_artifacts(config.project_dir, apply=apply)
    except Exception as exc:
        if isinstance(exc, ProjectCleanupError):
            raise
        raise ProjectCleanupError(f"Project cleanup failed: {exc}") from exc


def _run_input_inventory(config: ProjectConfiguration, preparation: dict) -> tuple[list[dict], str]:
    return project_scientific_input_inventory(config, preparation)


def _software_version() -> str:
    try:
        return version("openamundsen-da")
    except PackageNotFoundError:
        from openamundsen_da import __version__

        return __version__


def _required_run_outputs(config: ProjectConfiguration) -> tuple[Path | None, Path | None]:
    compact = (config.project_dir / "results" / "grids" / "da_output_grids.nc").resolve()
    da = config.project["data_assimilation"]
    benchmark = None
    batch = da.get("method") == "particle_batch_smoother"
    if not batch and project_benchmark_enabled(da):
        result_dir = (da.get("benchmark") or {}).get("output_dir", "results/benchmark")
        benchmark = (config.project_dir / result_dir / "manifest.json").resolve()
    perf_csv = (config.project_dir / "results" / "plots" / "perf" / "project_perf_metrics.csv").resolve()
    perf_plot = (config.project_dir / "results" / "plots" / "perf" / "project_perf.png").resolve()
    required = [perf_csv, perf_plot]
    if batch:
        root = config.project_dir / "results" / "pbs"
        required.append(root / "windows.json")
        for step in list_steps_sorted(config.project_dir):
            required.extend(root / step.name / name for name in (
                "analysis_manifest.json", "weights.csv", "evidence.csv", "daily_grids.nc",
                "daily_summaries.csv", "station_observations.csv", "catchment_swe.csv", "plots/summary.pdf",
            ))
    else:
        required.append(compact)
        if benchmark is not None:
            required.append(benchmark)
        if da.get("method") == "ensemble_open_loop":
            step, = list_steps_sorted(config.project_dir)
            required.extend(prior_weight_paths(step))
    required.extend(verification_consumers(config.project_dir))
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise ProjectRunError("Required run output(s) missing: " + ", ".join(str(path) for path in missing))
    if batch:
        return None, None
    if benchmark is None:
        return compact, None
    try:
        benchmark_data = json.loads(benchmark.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProjectRunError(f"Invalid benchmark manifest {benchmark}: {exc}") from exc
    if not isinstance(benchmark_data, dict):
        raise ProjectRunError(f"Benchmark manifest root must be an object: {benchmark}")
    return compact, benchmark


def _pbs_member_manifests(config: ProjectConfiguration) -> list[Path]:
    """Verify retained trajectories and return their member manifests for project provenance."""
    from openamundsen_da.core.runner import validate_pbs_trajectories

    count = int(config.project["data_assimilation"]["prior_forcing"]["ensemble_size"])
    manifests = []
    for step in list_steps_sorted(config.project_dir):
        members = [open_loop_dir(step), *(member_dir_for_index(step, i) for i in range(1, count + 1))]
        for member in members:
            path = member_run_manifest_path(member)
            try:
                data = load_manifest(path) or {}
                validate_pbs_trajectories(default_results_dir(member), data.get("pbs_trajectories"))
            except (ValueError, OSError) as exc:
                raise ProjectRunError(f"Cannot verify retained PBS member output at {path}: {exc}") from exc
            manifests.append(path)
    return manifests


def _forcing_run_outputs(config: ProjectConfiguration) -> list[Path]:
    """Collect particle forcing artifacts while restart states are still available."""
    da = config.project["data_assimilation"]
    batch = da.get("method") == "particle_batch_smoother"
    local = da.get("spatial_mode") == "semi_distributed" and not batch
    evolving = uses_evolving_forcing(da)
    if not local and not evolving:
        return []
    steps = list_steps_sorted(config.project_dir)
    files = [path for step in steps[:-1] for path in terrain_analysis_paths(step)] if local else []
    if batch:
        files.extend(_pbs_member_manifests(config))
    if da.get("ensemble_diversity"):
        from openamundsen_da.methods.pf.terrain_diversity_output import terrain_diversity_paths

        for step in steps[:-1]:
            for path in terrain_diversity_paths(step):
                if not path.is_file() or path.is_symlink():
                    raise ProjectRunError(f"Missing terrain ensemble diversity diagnostic: {path}")
                files.append(path)
    if evolving:
        checkpoints = walk_forcing_files(config.project_dir)
        manifests = {member_run_manifest_path(path.parent) for path in checkpoints}
        for path in [*checkpoints, *sorted(manifests)]:
            if not path.is_file() or path.is_symlink():
                raise ProjectRunError(f"Missing required forcing correction or member manifest: {path}")
            files.append(path)
    else:
        files.extend(member / FORCING_FILENAME for step in steps for member in list_member_dirs(step, "prior"))
    return files


def _member_counts(project_dir: Path) -> tuple[int, int, list[dict]]:
    completed = 0
    skipped = 0
    members: list[dict] = []
    paths = sorted(
        member_run_manifest_path(member)
        for step in list_steps_sorted(project_dir)
        for member in [
            open_loop_dir(step),
            *list_member_dirs(step / "ensembles", "prior"),
        ]
        if member_run_manifest_path(member).is_file()
    )
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectRunError(f"Invalid member manifest {path}: {exc}") from exc
        status = str(data.get("status", ""))
        if status == "success":
            completed += 1
        elif status == "skipped":
            skipped += 1
        else:
            raise ProjectRunError(f"Member manifest is not successful: {path} (status={status!r})")
        members.append(
            {
                "path": path.relative_to(project_dir).as_posix(),
                "status": status,
            }
        )
    if not members:
        raise ProjectRunError(f"No member run manifests found under {project_dir / 'steps'}")
    return completed, skipped, members


def _render_data(result: RenderResult, project_dir: Path) -> dict[str, list[str]]:
    return {
        "plots": [path.relative_to(project_dir).as_posix() for path in result.plot_paths],
        "maps": [path.relative_to(project_dir).as_posix() for path in result.map_paths],
        "reports": [path.relative_to(project_dir).as_posix() for path in result.report_paths],
    }


def _cleanup_data(result: CleanupResult, project_dir: Path) -> dict:
    return {
        "deleted_paths": [path.relative_to(project_dir).as_posix() for path in result.deleted_paths],
        "deleted_count": int(result.deleted_count or len(result.deleted_paths)),
        "eligible_count": int(result.eligible_count or len(result.eligible_paths)),
        "eligible_bytes": result.eligible_bytes,
        "freed_bytes": result.freed_bytes,
        "failures": [
            {"path": failure.path.relative_to(project_dir).as_posix(), "error": failure.error}
            for failure in result.failures
        ],
    }


def _result_from_manifest(
    *,
    config: ProjectConfiguration,
    manifest_path: Path,
    manifest: dict,
    status: WorkflowStatus,
) -> RunResult:
    compact, benchmark = _required_run_outputs(config)
    render = manifest.get("render") if isinstance(manifest.get("render"), dict) else {}
    cleanup = manifest.get("cleanup") if isinstance(manifest.get("cleanup"), dict) else {}
    render_result = RenderResult(
        project_dir=config.project_dir,
        status=status,
        plot_paths=tuple((config.project_dir / path).resolve() for path in render.get("plots", [])),
        map_paths=tuple((config.project_dir / path).resolve() for path in render.get("maps", [])),
        report_paths=tuple((config.project_dir / path).resolve() for path in render.get("reports", [])),
    )
    if config.project["data_assimilation"].get("method") == "ensemble_open_loop":
        for path in (*render_result.plot_paths, *render_result.map_paths, *render_result.report_paths):
            if not path.is_file():
                raise ProjectRunError(f"Missing rendered output {path}; rerun the project render command")
    deleted = tuple((config.project_dir / path).resolve() for path in cleanup.get("deleted_paths", []))
    cleanup_result = CleanupResult(
        project_dir=config.project_dir,
        status=WorkflowStatus.APPLIED,
        applied=True,
        eligible_paths=deleted,
        deleted_paths=deleted,
        failures=(),
        eligible_bytes=int(cleanup.get("eligible_bytes", 0)),
        freed_bytes=int(cleanup.get("freed_bytes", 0)),
        eligible_count=int(cleanup.get("eligible_count", len(deleted))),
        deleted_count=int(cleanup.get("deleted_count", len(deleted))),
    )
    return RunResult(
        setup_dir=config.setup_dir,
        project_dir=config.project_dir,
        results_dir=(config.project_dir / "results").resolve(),
        status=status,
        manifest_path=manifest_path.resolve(),
        step_dirs=tuple(path.resolve() for path in sorted((config.project_dir / "steps").glob("step_*"))),
        completed_members=int(manifest.get("completed_members", 0)),
        skipped_members=int(manifest.get("skipped_members", 0)),
        compact_output_path=compact,
        benchmark_manifest_path=benchmark,
        smoother_manifest_path=(config.project_dir / manifest["smoother_manifest"]).resolve()
        if manifest.get("smoother_manifest") else None,
        render_result=render_result,
        cleanup_result=cleanup_result,
        duration_seconds=float(manifest.get("duration_seconds", 0.0)),
    )


def run_project(
    project_dir: str | Path, *, max_workers: int | None = None,
    perf_metrics: tuple[str, ...] | None = None, perf_footer: bool = True,
) -> RunResult:
    """Execute one prepared project with hash-safe resume and atomic finalization."""
    config = load_project_configuration(project_dir)
    if str(config.project["run_mode"]).lower() != "single":
        raise ProjectRunError(
            "run_project supports run_mode: single; use the subdomains command tree for subdomain projects"
        )
    preparation_path = workflow_manifest_path(config.project_dir, "preparation")
    preparation = load_manifest(preparation_path)
    if preparation is None or preparation.get("status") != "success":
        raise ProjectRunError(f"A completed preparation manifest is required: {preparation_path}")

    da = config.project["data_assimilation"]
    reviewed = "reviewed_events" in preparation or reviewed_schedule(da)
    batch = da.get("method") == "particle_batch_smoother"
    if (batch or "ensemble_open_loop" in (da.get("method"), preparation.get("method"))
            or reviewed or "terrain_units" in da or "terrain_units" in preparation):
        _, current_digest = _preparation_inputs(config)
        if (preparation.get("input_digest") != current_digest
                or (reviewed and preparation.get("reviewed_events") != da["assimilation_events"])):
            raise ProjectRunError(
                "Reviewed schedule or preparation inputs changed; prepare the project again with overwrite enabled"
            )
    inputs, digest = _run_input_inventory(config, preparation)
    manifest_path = project_run_manifest_path(config.project_dir)
    existing = load_manifest(manifest_path)
    if existing is not None:
        if existing.get("run_input_schema_version") != RUN_INPUT_SCHEMA_VERSION:
            raise ProjectRunError(f"Unsupported run input contract in {manifest_path}")
        if existing.get("input_digest") != digest:
            raise ProjectRunError(
                f"Run inputs differ from manifest {manifest_path}; completed projects are immutable and "
                "mismatched runs cannot resume"
            )
        if existing.get("status") == "success":
            output_paths = [config.setup_dir / entry["path"] for entry in existing.get("outputs", [])]
            current_outputs = file_inventory(root=config.setup_dir, files=output_paths)
            if inventory_digest(current_outputs) != existing.get("output_digest"):
                raise ProjectRunError(f"Completed run outputs no longer match {manifest_path}")
            if batch:
                _pbs_member_manifests(config)
            return _result_from_manifest(
                config=config,
                manifest_path=manifest_path,
                manifest=existing,
                status=WorkflowStatus.REUSED,
            )
    else:
        results_dir = config.project_dir / "results"
        prepared_results = {config.setup_dir / entry["path"] for entry in preparation["outputs"]}
        unmanaged = [
            path for path in recursive_files(results_dir)
            if path.name != "run_manifest.json" and path not in prepared_results
        ]
        if unmanaged:
            raise ProjectRunError(
                f"Results exist without a project run manifest: {unmanaged[0]}; move or clean unmanaged outputs first"
            )

    from openamundsen_da.pipeline.project import (
        OrchestratorConfig,
        preadmit_project_storage,
        run_project as execute_project,
    )

    orchestrator_config = preadmit_project_storage(
        OrchestratorConfig(
            project_dir=config.project_dir,
            setup_dir=config.setup_dir,
            max_workers=max_workers,
            plot_workers=max_workers,
            overwrite=False,
            monitor_perf=True,
            perf_metrics=perf_metrics,
            perf_footer=perf_footer,
        )
    )
    started_at = datetime.now(timezone.utc)
    started = time.monotonic()
    manifest = {
        "operation": "run-project",
        "run_input_schema_version": RUN_INPUT_SCHEMA_VERSION,
        "status": "running",
        "started_at": started_at.isoformat(),
        "input_digest": digest,
        "inputs": inputs,
        "provenance": {
            "software_version": _software_version(),
            "image": os.environ.get("OPENAMUNDSEN_DA_IMAGE"),
            "image_digest": os.environ.get("OPENAMUNDSEN_DA_IMAGE_DIGEST"),
        },
        "stages": {
            "execution": "running",
            "render": "pending",
            "cleanup": "pending",
        },
    }
    if existing is not None:
        manifest["resumed_from_status"] = existing.get("status")
    write_manifest_atomic(manifest_path, manifest)
    try:
        render_result = execute_project(orchestrator_config)
        compact, benchmark = _required_run_outputs(config)
        forcing_outputs = _forcing_run_outputs(config)
        completed, skipped, members = _member_counts(config.project_dir)
        if not isinstance(render_result, RenderResult):
            raise ProjectRunError("Internal project execution did not return a RenderResult")
        if not render_result.report_paths or any(not path.is_file() for path in render_result.report_paths):
            raise ProjectRunError("Configured project report validation failed")
        manifest["stages"].update({"execution": "success", "render": "success", "cleanup": "running"})
        manifest["members"] = members
        write_manifest_atomic(manifest_path, manifest)

        cleanup_result = clean_project_artifacts(config.project_dir, apply=True)
        if cleanup_result.failures:
            raise ProjectRunError(
                f"Restart-state cleanup failed for {len(cleanup_result.failures)} artifact(s)"
            )
        if orchestrator_config.storage_admission_client is not None:
            orchestrator_config.storage_admission_client.transition(
                "cleanup_completed",
                removed_bytes=int(cleanup_result.freed_bytes),
                request_id="project:cleanup_completed",
                allow_existing_step_drain=True,
            )
        if capture_perf_snapshot(
            PerfMonitorConfig(project_dir=config.project_dir, run_start=started_at,
                              metrics=perf_metrics, show_footer=perf_footer)
        ) and not batch:
            for report_path in render_result.report_paths:
                build_project_collection_pdf(project_dir=config.project_dir, output=report_path)
        validate_retained_consumers(config.project_dir, require_complete=True)
        output_files = [
            path
            for path in recursive_files(config.project_dir / "results")
            if path.resolve() != manifest_path.resolve()
            and (config.project_dir / "results" / "plots" / "perf").resolve() not in path.resolve().parents
        ]
        if da.get("method") == "ensemble_open_loop":
            step, = list_steps_sorted(config.project_dir)
            # A reference may be rendered again after compact cleanup. Its identity
            # binds reusable scientific data; the render manifest tracks figures.
            rendered = {
                *render_result.plot_paths, *render_result.map_paths, *render_result.report_paths,
                render_completion_manifest_path(config.project_dir),
            }
            output_files = [path for path in output_files if path not in rendered]
            output_files.extend((*prior_weight_paths(step), step / "assim" / "prior_forcing_manifest.json"))
        output_files.extend(forcing_outputs)
        outputs = file_inventory(root=config.setup_dir, files=output_files)
        duration = time.monotonic() - started
        manifest.update(
            {
                "status": "success",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": duration,
                "completed_members": completed,
                "skipped_members": skipped,
                "compact_output": compact.relative_to(config.project_dir).as_posix() if compact else None,
                "benchmark_manifest": benchmark.relative_to(config.project_dir).as_posix() if benchmark else None,
                "render": _render_data(render_result, config.project_dir),
                "cleanup": _cleanup_data(cleanup_result, config.project_dir),
                "outputs": outputs,
                "output_digest": inventory_digest(outputs),
                "performance_outputs": [
                    "results/plots/perf/project_perf_metrics.csv",
                    "results/plots/perf/project_perf.png",
                    "results/plots/perf/project_perf_phases.csv",
                    "results/plots/perf/project_perf_phases.png",
                ],
            }
        )
        if da.get("method") == "ensemble_open_loop":
            manifest["method"] = "ensemble_open_loop"
        if batch:
            manifest["smoother_manifest"] = "results/pbs/windows.json"
        manifest["stages"]["cleanup"] = "success"
        write_manifest_atomic(manifest_path, manifest)
    except BaseException as exc:
        if isinstance(exc, LowDiskSpaceError):
            terminal_status = "paused_low_disk"
        else:
            terminal_status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        for stage, stage_status in manifest["stages"].items():
            if stage_status == "running":
                manifest["stages"][stage] = terminal_status
        manifest.update(
            {
                "status": terminal_status,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": time.monotonic() - started,
                "error": str(exc),
            }
        )
        write_manifest_atomic(manifest_path, manifest)
        if isinstance(exc, KeyboardInterrupt):
            raise
        if isinstance(exc, ProjectRunError):
            raise
        raise ProjectRunError(f"Project run failed: {exc}") from exc
    return _result_from_manifest(
        config=config,
        manifest_path=manifest_path,
        manifest=manifest,
        status=WorkflowStatus.COMPLETED,
    )


__all__ = ["clean_project", "prepare_project", "render_project", "run_project"]
