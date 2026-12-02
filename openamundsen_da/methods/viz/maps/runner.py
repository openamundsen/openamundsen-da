from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

import numpy as np
from loguru import logger

from openamundsen_da.io.paths import project_maps_output_dir
from openamundsen_da.methods.viz.maps.annotations import panel_date
from openamundsen_da.methods.viz.maps.config import (
    LayoutSpec,
    MapPanelSpec,
    MapRecipe,
    ProjectMapsConfig,
    default_project_maps_config_path,
    load_project_maps_config,
)
from openamundsen_da.methods.viz.maps.data import load_model_fields, load_static_context
from openamundsen_da.methods.viz.maps.generated import (
    GENERATED_DA_MAPS_SUBDIR,
    default_project_maps_rerun_command,
    generated_da_map_recipes,
    generated_da_maps_available,
)
from openamundsen_da.methods.viz.maps.render import RenderRuntimeCache, render_map_recipe
from openamundsen_da.methods.viz.maps.styles import nice_ceiling, require_variable_preset
from openamundsen_da.terrain_units import terrain_unit_paths
from openamundsen_da.util.loguru_utils import configure_cli_logger


_TERRAIN_MAP = MapRecipe(
    name="terrain_units",
    title="Terrain units",
    layout=LayoutSpec(nrows=1, ncols=1),
    panels=(MapPanelSpec(kind="terrain_units", row=0, col=0, show_scalebar=True),),
)


@dataclass(frozen=True)
class RecipeRenderResult:
    recipe_name: str
    output_path: Path


class ProjectMapRenderError(RuntimeError):
    def __init__(self, recipe_name: str, output_class: str | None = None, message: str | None = None):
        if message is None:
            message = str(output_class or "")
            output_class = "custom"
        self.recipe_name = recipe_name
        self.output_class = str(output_class or "custom")
        super().__init__(f"{self.output_class} map '{recipe_name}' failed: {message}")


def project_maps_enabled(project_dir: Path, config_path: Path | None = None) -> bool:
    target = Path(config_path) if config_path is not None else default_project_maps_config_path(Path(project_dir))
    return target.is_file() or terrain_unit_paths(project_dir)[0].is_file() or generated_da_maps_available(Path(project_dir))


def _filtered_names(config: ProjectMapsConfig, *, names: set[str] | None) -> ProjectMapsConfig:
    allowed_names = names or set(config.all_names())
    return ProjectMapsConfig(
        path=config.path,
        maps=tuple(item for item in config.maps if item.name in allowed_names),
    )


def _recipe_output_path(project_dir: Path, recipe: MapRecipe) -> Path:
    output_dir = project_maps_output_dir(project_dir)
    if recipe.output_subdir:
        output_dir = output_dir / recipe.output_subdir
    return output_dir / f"{recipe.output_stem}.png"


def render_prepared_terrain_map(project_dir: Path) -> Path:
    """Write the standalone static map immediately after preparing the terrain units."""
    return render_map_recipe(
        project_dir=project_dir,
        context=load_static_context(project_dir, refresh=True),
        recipe=_TERRAIN_MAP,
        output_path=_recipe_output_path(project_dir, _TERRAIN_MAP),
    )


def _paper_recipe(recipe: MapRecipe) -> MapRecipe:
    return replace(recipe, figure_title=None)


def _first_recipe_rows(recipe: MapRecipe, row_count: int) -> MapRecipe:
    if isinstance(row_count, bool) or not isinstance(row_count, int):
        raise ValueError("Project map profile row count must be an integer")
    if row_count < 1 or row_count > recipe.layout.nrows:
        raise ValueError(
            f"Project map profile row count for {recipe.name} must be between 1 "
            f"and {recipe.layout.nrows}"
        )

    crossing_panels = tuple(
        panel
        for panel in recipe.panels
        if panel.row < row_count < panel.row + panel.rowspan
    )
    if crossing_panels:
        raise ValueError(
            f"Project map profile row count for {recipe.name} would split a spanning panel"
        )

    height_ratios = recipe.layout.height_ratios
    if height_ratios:
        height_ratios = height_ratios[:row_count]
    return replace(
        recipe,
        layout=replace(
            recipe.layout,
            nrows=row_count,
            height_ratios=height_ratios,
        ),
        panels=tuple(panel for panel in recipe.panels if panel.row < row_count),
        row_labels=recipe.row_labels[:row_count] if recipe.row_labels else (),
        row_views=tuple(view for view in recipe.row_views if view.row < row_count),
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _resolve_effective_max_workers(max_workers: int | None, *, recipe_count: int) -> int:
    if recipe_count < 1:
        raise ValueError("recipe_count must be >= 1")
    available_cpus = os.cpu_count() or 1
    requested = available_cpus if max_workers is None else int(max_workers)
    return max(1, min(recipe_count, requested))


def _load_custom_project_maps_config(config_path: Path, *, allow_missing: bool) -> ProjectMapsConfig:
    if config_path.is_file():
        return load_project_maps_config(config_path)
    if allow_missing:
        return ProjectMapsConfig(path=config_path, maps=())
    raise FileNotFoundError(f"Project maps config not found: {config_path}")


def _effective_project_maps_config(project_dir: Path, config_path: Path) -> ProjectMapsConfig:
    generated = generated_da_map_recipes(project_dir)
    if terrain_unit_paths(project_dir)[0].is_file():
        generated = (*generated, _TERRAIN_MAP)
    custom = _load_custom_project_maps_config(config_path, allow_missing=True)
    names = [recipe.name for recipe in generated] + [recipe.name for recipe in custom.maps]
    if len(names) != len(set(names)):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"Project map recipe names must be unique across generated and custom maps: {', '.join(duplicates)}")
    output_stems = [recipe.output_stem for recipe in generated] + [recipe.output_stem for recipe in custom.maps]
    if len(output_stems) != len(set(output_stems)):
        duplicates = sorted({name for name in output_stems if output_stems.count(name) > 1})
        raise ValueError(f"Project map output names must be unique across generated and custom maps: {', '.join(duplicates)}")
    return ProjectMapsConfig(path=config_path, maps=tuple(generated) + tuple(custom.maps))


def _render_recipe_with_cache(
    *,
    project_dir: Path,
    recipe: MapRecipe,
    context,
    runtime_cache: RenderRuntimeCache | None = None,
) -> RecipeRenderResult:
    output_path = _recipe_output_path(project_dir, recipe)
    rendered_output = render_map_recipe(
        project_dir=project_dir,
        context=context,
        recipe=recipe,
        output_path=output_path,
        runtime_cache=runtime_cache,
    )
    return RecipeRenderResult(recipe_name=recipe.name, output_path=rendered_output)


def _collect_shared_model_vmax(project_dir: Path, recipes: tuple[MapRecipe, ...]) -> dict[str, float]:
    snow_depth_dates = sorted(
        {
            panel_date(panel, recipe.defaults)
            for recipe in recipes
            for panel in recipe.panels
            if panel.kind == "snow_depth"
            and panel.source not in {"increment", "analysis_increment"}
            and panel_date(panel, recipe.defaults) is not None
        }
    )
    if not snow_depth_dates:
        return {}

    preset = require_variable_preset("snowdepth_daily")
    fields = load_model_fields(project_dir, "snowdepth_daily", tuple(snow_depth_dates))
    max_value = 0.0
    for field in fields:
        arrays = [field.open_loop, field.ens_mean]
        if field.analysis_mean is not None:
            arrays.append(field.analysis_mean)
        for arr in arrays:
            finite = np.asarray(arr, dtype=float)
            finite = finite[np.isfinite(finite)]
            if finite.size:
                max_value = max(max_value, float(finite.max()))
    return {
        "snowdepth_daily": nice_ceiling(max_value, step=preset.max_step, minimum=preset.max_floor),
    }


def _render_recipe_worker(project_dir: Path, recipe: MapRecipe, shared_model_vmax: dict[str, float] | None = None) -> RecipeRenderResult:
    project_dir = Path(project_dir).resolve()
    try:
        context = load_static_context(project_dir)
        return _render_recipe_with_cache(
            project_dir=project_dir,
            recipe=recipe,
            context=context,
            runtime_cache=RenderRuntimeCache(shared_model_vmax=dict(shared_model_vmax or {})),
        )
    except Exception as exc:
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from None


def _output_class(recipe: MapRecipe) -> str:
    return "generated" if recipe.output_subdir == GENERATED_DA_MAPS_SUBDIR or recipe == _TERRAIN_MAP else "custom"


def _shared_range_recipes_for_selection(
    selected_recipes: tuple[MapRecipe, ...],
    all_recipes: tuple[MapRecipe, ...],
) -> tuple[MapRecipe, ...]:
    if any(recipe.output_subdir == GENERATED_DA_MAPS_SUBDIR for recipe in selected_recipes):
        return tuple(recipe for recipe in all_recipes if recipe.output_subdir == GENERATED_DA_MAPS_SUBDIR)
    return selected_recipes


def _render_project_maps_sequential(
    project_dir: Path,
    recipes: tuple[MapRecipe, ...],
    *,
    shared_range_recipes: tuple[MapRecipe, ...] | None = None,
) -> list[Path]:
    context = load_static_context(project_dir)
    runtime_cache = RenderRuntimeCache(shared_model_vmax=_collect_shared_model_vmax(project_dir, shared_range_recipes or recipes))
    outputs: list[Path] = []
    for recipe in recipes:
        logger.info("Starting {} map {}", _output_class(recipe), recipe.name)
        try:
            result = _render_recipe_with_cache(
                project_dir=project_dir,
                recipe=recipe,
                context=context,
                runtime_cache=runtime_cache,
            )
        except Exception as exc:
            logger.error("Failed {} map {}: {}", _output_class(recipe), recipe.name, exc)
            raise ProjectMapRenderError(recipe.name, _output_class(recipe), str(exc)) from exc
        logger.info("Finished map {} -> {}", result.recipe_name, result.output_path)
        outputs.append(result.output_path)
    return outputs


def _render_project_maps_parallel(
    project_dir: Path,
    recipes: tuple[MapRecipe, ...],
    *,
    max_workers: int,
    shared_range_recipes: tuple[MapRecipe, ...] | None = None,
) -> list[Path]:
    output_by_name: dict[str, Path] = {}
    shared_model_vmax = _collect_shared_model_vmax(project_dir, shared_range_recipes or recipes)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_by_recipe = {}
        for recipe in recipes:
            logger.info("Starting {} map {}", _output_class(recipe), recipe.name)
            future = executor.submit(_render_recipe_worker, project_dir, recipe, shared_model_vmax)
            future_by_recipe[future] = recipe
        try:
            for future in as_completed(future_by_recipe):
                recipe = future_by_recipe[future]
                try:
                    result = future.result()
                except Exception as exc:
                    logger.error("Failed {} map {}: {}", _output_class(recipe), recipe.name, exc)
                    raise ProjectMapRenderError(recipe.name, _output_class(recipe), str(exc)) from exc
                logger.info("Finished map {} -> {}", result.recipe_name, result.output_path)
                output_by_name[result.recipe_name] = result.output_path
        except Exception:
            for future in future_by_recipe:
                future.cancel()
            raise
    return [output_by_name[recipe.name] for recipe in recipes]


def render_project_maps(
    *,
    project_dir: Path,
    config_path: Path | None = None,
    names: set[str] | None = None,
    max_workers: int | None = None,
) -> list[Path]:
    project_dir = Path(project_dir).resolve()
    target_config = (Path(config_path) if config_path is not None else default_project_maps_config_path(project_dir)).resolve()
    config = _effective_project_maps_config(project_dir, target_config)
    filtered = _filtered_names(config, names=names)
    if not filtered.maps:
        raise ValueError("Project maps selection resolved to no recipes")
    shared_range_recipes = _shared_range_recipes_for_selection(filtered.maps, config.maps)
    effective_workers = _resolve_effective_max_workers(max_workers, recipe_count=len(filtered.maps))
    logger.info(
        "Rendering {} project map(s) from generated events + {} with {} worker(s) ...",
        len(filtered.maps),
        target_config,
        effective_workers,
    )
    if effective_workers == 1:
        return _render_project_maps_sequential(project_dir, filtered.maps, shared_range_recipes=shared_range_recipes)
    return _render_project_maps_parallel(
        project_dir,
        filtered.maps,
        max_workers=effective_workers,
        shared_range_recipes=shared_range_recipes,
    )


def render_project_map_profile(
    *,
    project_dir: Path,
    output_root: Path,
    names: set[str],
    strip_figure_titles: bool = False,
    row_counts: Mapping[str, int] | None = None,
) -> list[Path]:
    """Render an explicit developer profile without changing public outputs.

    Profile rendering is deliberately sequential because publication profiles
    contain only a small, selected set of recipes. Shared ranges still use the
    complete generated DA-map collection so selected maps remain numerically
    and visually consistent with the canonical public render.
    """
    project_dir = Path(project_dir).resolve()
    output_root = Path(output_root).resolve()
    if not names:
        raise ValueError("Project map profile requires at least one recipe name")
    row_counts = dict(row_counts or {})
    unexpected_row_counts = sorted(set(row_counts) - names)
    if unexpected_row_counts:
        raise ValueError(
            "Project map profile row counts include unselected recipe(s): "
            + ", ".join(unexpected_row_counts)
        )

    config_path = default_project_maps_config_path(project_dir).resolve()
    config = _effective_project_maps_config(project_dir, config_path)
    filtered = _filtered_names(config, names=names)
    selected_names = set(filtered.all_names())
    missing_names = sorted(names - selected_names)
    if missing_names:
        raise ValueError(f"Unknown project map profile recipe(s): {', '.join(missing_names)}")

    shared_range_recipes = _shared_range_recipes_for_selection(filtered.maps, config.maps)
    context = load_static_context(project_dir)
    runtime_cache = RenderRuntimeCache(
        shared_model_vmax=_collect_shared_model_vmax(project_dir, shared_range_recipes)
    )
    outputs: list[Path] = []
    for recipe in filtered.maps:
        profile_recipe = _paper_recipe(recipe) if strip_figure_titles else recipe
        if recipe.name in row_counts:
            profile_recipe = _first_recipe_rows(profile_recipe, row_counts[recipe.name])
        output_dir = output_root / recipe.output_subdir if recipe.output_subdir else output_root
        output_path = output_dir / f"{recipe.output_stem}.png"
        logger.info("Starting profile map {}", recipe.name)
        try:
            rendered_output = render_map_recipe(
                project_dir=project_dir,
                context=context,
                recipe=profile_recipe,
                output_path=output_path,
                runtime_cache=runtime_cache,
            )
        except Exception as exc:
            logger.error("Failed profile map {}: {}", recipe.name, exc)
            raise ProjectMapRenderError(recipe.name, "profile", str(exc)) from exc
        logger.info("Finished profile map {} -> {}", recipe.name, rendered_output)
        outputs.append(rendered_output)
    return outputs


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="oa-da-plot-project-maps",
        description="Render generated DA maps plus optional custom YAML project maps.",
    )
    parser.add_argument("--project-dir", required=True, type=Path, help="Project directory")
    parser.add_argument("--config", type=Path, help="Override custom maps config path (default: <project>/maps.yml)")
    parser.add_argument("--name", action="append", help="Restrict rendering to one or more recipe ids")
    parser.add_argument(
        "--max-workers",
        type=_positive_int,
        help="Maximum recipe render workers (default: auto, clamped to visible CPUs and selected recipe count)",
    )
    parser.add_argument("--log-level", default="INFO", help="Log level (default: INFO)")
    args = parser.parse_args(argv)

    configure_cli_logger(args.log_level)
    try:
        outputs = render_project_maps(
            project_dir=Path(args.project_dir),
            config_path=Path(args.config) if args.config else None,
            names=set(args.name or ()),
            max_workers=args.max_workers,
        )
    except Exception as exc:
        rerun = default_project_maps_rerun_command(
            Path(args.project_dir),
            recipe_name=(args.name or [None])[0] if args.name and len(args.name) == 1 else None,
            config_path=Path(args.config) if args.config else None,
        )
        logger.error("Project maps rendering failed: {}", exc)
        logger.error("Rerun project maps with: {}", rerun)
        return 1

    logger.info("Project maps rendering complete -> {} output(s)", len(outputs))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(cli_main())
