"""Propagate and reweight complete, unresampled openAMUNDSEN trajectories."""

from datetime import datetime
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from loguru import logger

from openamundsen_da.core.constants import STATE_DEFAULT_NAME
from openamundsen_da.core.launch import launch_members
from openamundsen_da.core.prior_forcing import build_prior_ensemble
from openamundsen_da.core.runner import _state_output_name
from openamundsen_da.core.terrain_forcing import active_unit_ids
from openamundsen_da.io.paths import (
    default_results_dir, list_member_dirs, list_steps_sorted, open_loop_dir,
    read_step_config, state_pointer_path,
)
from openamundsen_da.manifests import write_manifest_atomic
from openamundsen_da.methods.pbs.windows import window_root, window_steps_for_events
from openamundsen_da.results import RenderResult, WorkflowStatus
from openamundsen_da.terrain_units import read_terrain_unit_grid
from openamundsen_da.util.da_events import load_assimilation_events
from openamundsen_da.util.landcover_mask import resolve_landcover_mask
from openamundsen_da.util.parallel import pick_max_workers
from openamundsen_da.util.roi_grid import ensure_setup_roi_grid
from openamundsen_da.util.storage_admission import accounting_summary_from_paths
from openamundsen_da.util.validation import validate_assimilation_requirements
from openamundsen_da.util.verification_times import project_verification_windows


def _link_previous_members(previous, current, members, filename):
    for member in [open_loop_dir(current), *members]:
        parent = previous / "ensembles" / "prior" / member.name
        checkpoint = default_results_dir(parent) / filename
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing same-member PBS checkpoint: {checkpoint}")
        pointer = state_pointer_path(member)
        write_manifest_atomic(pointer, {"path": os.path.relpath(checkpoint, pointer.parent)})


def render_batch_project(project_dir: Path, *, regenerate: bool = True) -> RenderResult:
    from openamundsen_da.methods.pbs.plots import render_window_plots

    plots, reports = [], []
    for step in list_steps_sorted(project_dir):
        directory = window_root(project_dir) / step.name
        if regenerate:
            render_window_plots(setup_dir=project_dir.parent.parent, project_dir=project_dir,
                                step_dir=step, weights=pd.read_csv(directory / "weights.csv"),
                                output_dir=directory)
        reports.append(directory / "plots" / "summary.pdf")
        plots.extend(sorted((directory / "plots").glob("*.png")))
    return RenderResult(project_dir, WorkflowStatus.COMPLETED, tuple(plots), (), tuple(reports))


def _publish_window(cfg, step, evidence, members, units, verification):
    """Write all products from one set of window weights before finalizing the run."""
    from openamundsen_da.methods.pbs.evidence import analyze_batch
    from openamundsen_da.methods.pbs.summaries import write_window_summaries

    root = window_root(cfg.project_dir)
    destination = root / step.name
    with TemporaryDirectory(prefix=f".{step.name}-", dir=root) as temporary:
        staged = Path(temporary)
        weights = analyze_batch(
            output_dir=staged, events=evidence, member_ids=[member.name for member in members],
            unit_ids=units,
        )
        write_window_summaries(
            setup_dir=cfg.setup_dir, project_dir=cfg.project_dir, step_dir=step,
            weights=weights, output_dir=staged,
        )
        for path in sorted(staged.rglob("*")):
            if path.is_file():
                target = destination / path.relative_to(staged)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)

    outputs = [path for path in destination.rglob("*") if path.is_file()]
    if verification:
        from openamundsen_da.benchmark.verification_probability import write_verification_probability

        for field, matches in verification.items():
            for model_time, observation_times in matches.items():
                outputs.append(write_verification_probability(
                    cfg.setup_dir, cfg.project_dir, step, model_time, observation_times, field=field,
                ))
    return accounting_summary_from_paths(
        completed_step=step.name, root=cfg.project_dir,
        paths=outputs, source="pbs_window",
    )


def run_batch_project(cfg, config):
    """Run each window from its own prior, retaining the raw member trajectories."""
    from openamundsen_da.methods.pbs.evidence import dated_evidence
    from openamundsen_da.pipeline.project import (
        _compute_prior_step_diagnostics, _find_roi, _resolve_wet_snow_classification_config,
        _run_assimilation_for_event, _saved_storage_summary, _setup_logger, _storage_summary,
    )

    project = cfg.project_dir
    client = cfg.storage_admission_client
    workers = pick_max_workers(cfg.max_workers)
    da = config.project["data_assimilation"]
    steps = list_steps_sorted(project)
    events = load_assimilation_events(project)
    assigned = window_steps_for_events(steps, events)
    verification = project_verification_windows(config, steps)
    project_clock_time = datetime.fromisoformat(str(config.project["start_date"])).time()
    validate_assimilation_requirements(cfg.setup_dir, project, steps, events)
    _setup_logger(project, cfg.log_level)
    ensure_setup_roi_grid(cfg.setup_dir)
    roi = _find_roi(cfg.setup_dir)
    landcover = resolve_landcover_mask(cfg.setup_dir, project)
    grid = read_terrain_unit_grid(project) if da.get("spatial_mode") == "semi_distributed" else None
    units = active_unit_ids(grid) if grid is not None else None
    state_filename = _state_output_name(da.get("restart", {}).get("state_pattern", STATE_DEFAULT_NAME))
    root = window_root(project)
    root.mkdir(exist_ok=True, parents=True)
    windows = []
    summary = None

    for index, step in enumerate(steps):
        if index:
            client.admit_step(step.name, summary=summary, request_id=f"{client.leaf_id}:admit:{step.name}",
                              allow_existing_step_drain=(step / "assim/prior_forcing_manifest.json").is_file())
        forcing = build_prior_ensemble(input_meteo_dir=cfg.setup_dir / "meteo", project_dir=project,
                                      step_dir=step, max_workers=workers, overwrite=cfg.overwrite)
        members = list_member_dirs(step, "prior")
        if index:
            _link_previous_members(steps[index - 1], step, members, state_filename)
        launch = launch_members(project_dir=project, setup_dir=cfg.setup_dir, step_dir=step, ensemble="prior",
                                max_workers=workers, overwrite=cfg.overwrite, results_root=None,
                                log_level=cfg.log_level, state_pattern=None)
        if launch["summary"]["failed"]:
            raise RuntimeError(f"PBS member propagation failed in {step.name}")
        summary = _storage_summary(forcing).merged(_storage_summary(launch["storage_accounting"]))
        scheduled = [ev for owner, ev in zip(assigned, events, strict=True) if owner == step]
        variables = {ev.variable for ev in scheduled}
        wet = bool({"wet_snow", "wet_snow_line"} & variables)
        if wet:
            diagnostics = _compute_prior_step_diagnostics(
                cfg=cfg, step_dir=step, roi=roi, lc_cfg=landcover, workers=workers, scf_enabled=False,
                wet_snow_enabled=True, wet_snow_classification=_resolve_wet_snow_classification_config(
                    project, wet_snow_enabled=True),
            )
            summary = summary.merged(diagnostics)
        bounds = read_step_config(step)
        evidence = []
        for event in scheduled:
            rows, _, _ = _run_assimilation_for_event(
                cfg=cfg, step_dir=step, roi=roi, lc_cfg=landcover, assim_dir=step / "assim",
                ev=event, assim_dt=datetime.combine(event.date, project_clock_time), unit_grid=grid,
                evidence_only=True,
            )
            evidence.append(dated_evidence(event, rows))

        summary = summary.merged(_publish_window(cfg, step, evidence, members, units, verification.get(step, {})))
        # Admission requests must replay the original payload, even when the
        # model reuses a member and reports fewer bytes written on this attempt.
        summary = _saved_storage_summary(step, summary, cfg.overwrite, "pbs_storage_accounting.json")
        windows.append({"step": step.name, "start": str(bounds["start_date"]), "end": str(bounds["end_date"]),
                        "observations": len(scheduled), "directory": step.name})
        logger.info("PBS window {} complete ({} scheduled dates)", step.name, len(scheduled))

    client.reconcile_finalization(request_id=f"{client.leaf_id}:reconcile_finalization")
    client.transition("project_finalizing", summary=summary, request_id=f"{client.leaf_id}:project_finalizing")
    write_manifest_atomic(root / "windows.json", {"method": "particle_batch_smoother",
                          "spatial_mode": da.get("spatial_mode", "domain_wide"), "windows": windows})
    result = render_batch_project(project, regenerate=False)
    client.transition("leaf_finalized", request_id=f"{client.leaf_id}:leaf_finalized")
    return result
