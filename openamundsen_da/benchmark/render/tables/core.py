"""Benchmark table and manifest writers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..common import STREAM_ORDER, ensure_dir


_VARIABLE_ORDER = ("scf", "wet_snow", "wet_snow_line", "station_hs", "station_swe")


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _sort_variable(variable: str) -> tuple[int, str]:
    token = str(variable)
    try:
        return (_VARIABLE_ORDER.index(token), token)
    except ValueError:
        return (len(_VARIABLE_ORDER), token)


def _sort_stream(stream: str) -> tuple[int, str]:
    token = str(stream)
    try:
        return (STREAM_ORDER.index(token), token)
    except ValueError:
        return (len(STREAM_ORDER), token)


def _ordered_sort(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    working = df.copy()
    if "variable" in working.columns:
        working["_variable_order"] = working["variable"].map(_sort_variable)
    if "stream" in working.columns:
        working["_stream_order"] = working["stream"].map(_sort_stream)
    sort_cols = [col for col in ("assimilation_date", "_variable_order", "_stream_order") if col in working.columns]
    if sort_cols:
        working = working.sort_values(sort_cols)
    drop_cols = [col for col in ("_variable_order", "_stream_order") if col in working.columns]
    return working.drop(columns=drop_cols).reset_index(drop=True)


def write_case_tables(results_dir: Path, case_scores: pd.DataFrame) -> dict[str, Path]:
    cases_dir = ensure_dir(results_dir / "cases")
    outputs: dict[str, Path] = {}

    continuous = case_scores[case_scores["score_set"] == "continuous"].copy()
    analysis = case_scores[case_scores["score_set"] == "analysis"].copy()

    continuous_path = cases_dir / "continuous_case_scores.csv"
    continuous.to_csv(continuous_path, index=False)
    outputs["continuous_cases"] = continuous_path

    analysis_path = cases_dir / "analysis_case_scores.csv"
    analysis.to_csv(analysis_path, index=False)
    outputs["analysis_cases"] = analysis_path
    return outputs


def write_score_tables(
    results_dir: Path,
    *,
    event_scores: pd.DataFrame,
    project_scores: pd.DataFrame,
    reliability: pd.DataFrame,
) -> dict[str, Path]:
    scores_dir = ensure_dir(results_dir / "scores")
    outputs: dict[str, Path] = {}

    event_path = scores_dir / "event_scores.csv"
    event_scores.to_csv(event_path, index=False)
    outputs["event_scores"] = event_path

    project_path = scores_dir / "project_scores.csv"
    project_scores.to_csv(project_path, index=False)
    outputs["project_scores"] = project_path

    reliability_path = scores_dir / "project_reliability.csv"
    reliability.to_csv(reliability_path, index=False)
    outputs["project_reliability"] = reliability_path
    return outputs


_DAILY_KEYS = ["assimilation_date", "variable", "stream"]
_LEGACY_METRICS = ["crpss", "ner", "zskill", "bias"]
_PAIRED_COLUMNS = {
    "n_crps_pairs": "n_crps_pairs",
    "prior_crps_paired": "prior_crps",
    "posterior_crps_paired": "posterior_crps",
    "crpss_vs_prior": "crpss_vs_prior",
}


def daily_paired_crps(event_scores: pd.DataFrame) -> pd.DataFrame:
    """Pool event-level paired CRPS over observations in each update date, variable and stream."""
    columns = [*_DAILY_KEYS, *_PAIRED_COLUMNS.values()]
    if event_scores.empty or not _PAIRED_COLUMNS.keys() <= set(event_scores.columns):
        return pd.DataFrame(columns=columns)

    posterior = event_scores.loc[
        (event_scores["score_set"] == "analysis") & (event_scores["representation"] == "posterior")
    ].rename(columns=_PAIRED_COLUMNS).copy()
    date_column = "date" if "date" in posterior else "timestamp"
    posterior["assimilation_date"] = pd.to_datetime(posterior[date_column]).dt.normalize()
    metrics = ["prior_crps", "posterior_crps"]
    counts = posterior["n_crps_pairs"]
    posterior[metrics] = posterior[metrics].mul(counts, axis="index")
    pooled = posterior.groupby(_DAILY_KEYS, dropna=False)[["n_crps_pairs", *metrics]].sum()
    pooled[metrics] = pooled[metrics].div(pooled["n_crps_pairs"].where(pooled["n_crps_pairs"] > 0), axis="index")
    pooled["crpss_vs_prior"] = 1.0 - pooled["posterior_crps"] / pooled["prior_crps"].where(pooled["prior_crps"] > 0)
    return pooled.reset_index().reindex(columns=columns)


def _analysis_daily_summary(event_scores: pd.DataFrame) -> pd.DataFrame:
    keys = [*_DAILY_KEYS, "representation"]
    analysis = event_scores[
        (event_scores["score_set"] == "analysis")
        & (event_scores["representation"].isin(["prior", "posterior"]))
    ].copy()
    if analysis.empty:
        return pd.DataFrame(columns=[*keys, *_LEGACY_METRICS, "rmse", "mean_error"])
    analysis["assimilation_date"] = pd.to_datetime(analysis["date"]).dt.normalize()
    analysis = analysis.reindex(columns=[*keys, *_LEGACY_METRICS, "rmse", "n_rmse", "n_cases"])
    # RMSE uses eligible cases after the station uncertainty filter. Mean error uses all cases.
    analysis["sum_sq_error"] = analysis["rmse"].pow(2) * analysis["n_rmse"]
    analysis["sum_error"] = analysis["bias"] * analysis["n_cases"]
    groups = analysis.groupby(keys, dropna=False)
    summary = groups[_LEGACY_METRICS].mean()
    totals = groups[["n_rmse", "sum_sq_error", "n_cases", "sum_error"]].sum(min_count=1)
    summary["rmse"] = np.sqrt(totals["sum_sq_error"] / totals["n_rmse"].where(totals["n_rmse"] > 0))
    summary["mean_error"] = totals["sum_error"] / totals["n_cases"].where(totals["n_cases"] > 0)
    return summary.reset_index()


def _wide_metrics(rows: pd.DataFrame, keys: list[str], metrics: list[str], prefix: str = "") -> pd.DataFrame:
    """Give each representation its own metric columns, retaining rows with undefined scores."""
    values = rows.reindex(columns=[*keys, "representation", *metrics])
    wide = values.set_index([*keys, "representation"]).unstack("representation")
    wide.columns = [f"{prefix}{representation}_{metric}" for metric, representation in wide.columns]
    return wide.reset_index()


def build_project_summary_table(
    *,
    event_scores: pd.DataFrame,
    project_scores: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "variable",
        "stream",
        "n_project_points",
        "whole_project_crpss",
        "whole_project_ner",
        "whole_project_zskill",
        "whole_project_bias",
        "n_update_dates",
        "update_prior_crpss",
        "update_posterior_crpss",
        "update_prior_ner",
        "update_posterior_ner",
        "update_prior_zskill",
        "update_posterior_zskill",
        "update_prior_bias",
        "update_posterior_bias",
        "update_n_crps_pairs",
        "update_prior_crps",
        "update_posterior_crps",
        "update_crpss_vs_prior",
        "update_prior_rmse",
        "update_posterior_rmse",
    ]
    if project_scores.empty:
        return pd.DataFrame(columns=columns)

    whole_project = project_scores[
        (project_scores["score_set"] == "continuous")
        & (project_scores["representation"] == "da_informed_ensemble")
    ][["variable", "stream", "n_cases", "crpss", "ner", "zskill", "bias"]].rename(
        columns={
            "n_cases": "n_project_points",
            "crpss": "whole_project_crpss",
            "ner": "whole_project_ner",
            "zskill": "whole_project_zskill",
            "bias": "whole_project_bias",
        }
    )

    update_metrics = project_scores[
        (project_scores["score_set"] == "analysis")
        & (project_scores["representation"].isin(["prior", "posterior"]))
    ]
    keys = ["variable", "stream"]
    update_wide = _wide_metrics(update_metrics, keys, [*_LEGACY_METRICS, "rmse"], prefix="update_")
    posterior = update_metrics.loc[update_metrics["representation"] == "posterior"]
    paired = posterior.reindex(columns=[*keys, *_PAIRED_COLUMNS]).rename(
        columns={source: f"update_{name}" for source, name in _PAIRED_COLUMNS.items()}
    )
    update_wide = update_wide.merge(paired, on=keys, how="left")

    daily_updates = _analysis_daily_summary(event_scores)
    if daily_updates.empty:
        update_counts = pd.DataFrame(columns=["variable", "stream", "n_update_dates"])
    else:
        update_counts = (
            daily_updates.groupby(["variable", "stream"], dropna=False)["assimilation_date"]
            .nunique()
            .reset_index(name="n_update_dates")
        )

    merged = whole_project.merge(update_wide, on=["variable", "stream"], how="outer")
    merged = merged.merge(update_counts, on=["variable", "stream"], how="left")
    merged["n_update_dates"] = merged["n_update_dates"].fillna(0).astype(int)
    if "n_project_points" in merged.columns:
        merged["n_project_points"] = merged["n_project_points"].astype("Int64")
    return _ordered_sort(merged.reindex(columns=columns))


def build_update_summary_table(event_scores: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "assimilation_date",
        "variable",
        "stream",
        "prior_crpss",
        "posterior_crpss",
        "prior_ner",
        "posterior_ner",
        "prior_zskill",
        "posterior_zskill",
        "prior_bias",
        "posterior_bias",
        "delta_crpss",
        "delta_ner",
        "delta_zskill",
        "delta_abs_bias",
        *_PAIRED_COLUMNS.values(),
        "prior_rmse",
        "posterior_rmse",
        "prior_mean_error",
        "posterior_mean_error",
    ]
    daily_updates = _analysis_daily_summary(event_scores)
    if daily_updates.empty:
        return pd.DataFrame(columns=columns)

    metrics = [*_LEGACY_METRICS, "rmse", "mean_error"]
    wide = _wide_metrics(daily_updates, _DAILY_KEYS, metrics).reindex(
        columns=[*_DAILY_KEYS, *(f"{rep}_{metric}" for rep in ("prior", "posterior") for metric in metrics)]
    )
    paired = daily_paired_crps(event_scores)
    if not paired.empty:
        wide = wide.merge(paired, on=_DAILY_KEYS, how="left")
    wide["delta_crpss"] = wide["posterior_crpss"] - wide["prior_crpss"]
    wide["delta_ner"] = wide["posterior_ner"] - wide["prior_ner"]
    wide["delta_zskill"] = wide["posterior_zskill"] - wide["prior_zskill"]
    wide["delta_abs_bias"] = wide["prior_bias"].abs() - wide["posterior_bias"].abs()
    wide["assimilation_date"] = pd.to_datetime(wide["assimilation_date"]).dt.date
    return _ordered_sort(wide.reindex(columns=columns))


def write_summary_tables(
    results_dir: Path,
    *,
    event_scores: pd.DataFrame,
    project_scores: pd.DataFrame,
    reliability: pd.DataFrame,
) -> tuple[dict[str, Path], dict[str, pd.DataFrame]]:
    del reliability
    tables_dir = ensure_dir(results_dir / "tables")
    outputs: dict[str, Path] = {}
    tables: dict[str, pd.DataFrame] = {}

    stale_names = (
        "project_summary_wide.csv",
        "event_summary_wide.csv",
        "reliability_summary_wide.csv",
        "improvement_summary.csv",
        "project_summary_wide.md",
        "event_summary_wide.md",
        "reliability_summary_wide.md",
        "improvement_summary.md",
    )
    for stale_name in stale_names:
        stale_path = tables_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    project_summary = build_project_summary_table(event_scores=event_scores, project_scores=project_scores)
    project_path = tables_dir / "project_summary.csv"
    project_summary.to_csv(project_path, index=False)
    outputs["project_summary"] = project_path
    tables["project_summary"] = project_summary

    update_summary = build_update_summary_table(event_scores)
    update_path = tables_dir / "update_summary.csv"
    update_summary.to_csv(update_path, index=False)
    outputs["update_summary"] = update_path
    tables["update_summary"] = update_summary
    return outputs, tables


def write_summary_markdown(
    results_dir: Path,
    *,
    project_dir: Path,
    benchmark_variables: list[str],
    independent_variables: list[str],
    project_summary: pd.DataFrame,
    update_summary: pd.DataFrame,
) -> Path:
    out = results_dir / "summary.md"
    _ensure_parent(out)

    lines = [
        "# Benchmark Summary",
        "",
        f"Project: `{project_dir.name}`",
        "",
        f"Benchmark variables: `{', '.join(benchmark_variables)}`",
        "",
        f"Independent benchmark additions: `{', '.join(independent_variables) if independent_variables else 'none'}`",
        "",
        "Update-date CRPSS compares the posterior with the weighted prior at the same observations. "
        "Whole-project skill compares the DA-informed ensemble with the deterministic open loop.",
        "",
        "## Core Outputs",
        "",
        "- `results/plots/assim/scores/performance_scores.png` shows skill on project assimilation dates.",
        "- `results/benchmark/tables/project_summary.csv` includes continuous scores and update scores pooled across dates.",
        "- `results/benchmark/tables/update_summary.csv` gives matched CRPS, prior-relative skill and weighted-mean errors by date, variable and stream.",
        "",
        "## Whole-Project Highlights",
        "",
    ]

    if project_summary.empty:
        lines.append("- No whole-project benchmark rows were available.")
    else:
        for row in project_summary.itertuples(index=False):
            lines.append(
                "- "
                f"`{row.variable}` (`{row.stream}`): "
                f"`CRPSS relative to open loop={float(row.whole_project_crpss):.3f}` "
                f"`NER={float(row.whole_project_ner):.3f}` "
                + (
                    f"`zSkill={float(row.whole_project_zskill):.3f}` "
                    if pd.notna(getattr(row, "whole_project_zskill", np.nan))
                    else ""
                )
                + f"`bias={float(row.whole_project_bias):.3f}`"
            )

    lines.extend(["", "## Update-Date Highlights", ""])
    if update_summary.empty:
        lines.append("- No assimilation-date benchmark rows were available.")
    elif "n_crps_pairs" not in update_summary or update_summary["n_crps_pairs"].isna().all():
        lines.append("Paired update scores are unavailable in these benchmark results.")
    else:
        lines.extend([
            "Up to six updates ordered by CRPSS relative to prior. RMSE and mean error describe the weighted ensemble mean.",
            "",
            "| Date | Variable | Stream | Pairs | Prior CRPS | Posterior CRPS | CRPSS relative to prior | Prior RMSE | Posterior RMSE | Prior mean error | Posterior mean error |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        best_rows = update_summary.sort_values("crpss_vs_prior", ascending=False, kind="stable").head(6)
        for row in best_rows.itertuples(index=False):
            metrics = [
                row.prior_crps, row.posterior_crps, row.crpss_vs_prior,
                row.prior_rmse, row.posterior_rmse, row.prior_mean_error, row.posterior_mean_error,
            ]
            values = [f"{value:.3f}" if pd.notna(value) else "—" for value in metrics]
            pairs = str(int(row.n_crps_pairs)) if pd.notna(row.n_crps_pairs) else "—"
            cells = [str(row.assimilation_date), row.variable, row.stream, pairs, *values]
            lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Interpretation Notes",
            "",
            "- `assimilation_fit` identifies a station reading used in the likelihood, or an assimilated satellite variable/date pair.",
            "- `withheld` identifies a deliberately reserved station reading. A nearby assimilated station may still influence its modeled value.",
            "- `unused` identifies a valid unused reading on a station update. `unknown` indicates insufficient evidence of participation.",
            "- `semi_independent` means the exact variable/date pair was not assimilated, but a same-variable or sister-station assimilation has already happened by that date.",
            "- `independent` means no same-variable assimilation has happened yet by that date and no active sister-station linkage applies.",
            "- Positive CRPSS relative to prior means the update reduced the mean CRPS of the paired observations. "
            "Skill is undefined when the mean prior CRPS is zero or no pairs are available.",
            "- The existing `crpss` and `ner` columns measure improvement over the deterministic open loop.",
            "- Positive `zSkill` indicates improvement in sigma-normalized station residual skill over `open_loop`.",
            "- Positive `delta_abs_bias` means the posterior reduced absolute bias relative to the prior.",
        ]
    )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def write_manifest(
    results_dir: Path,
    *,
    project_dir: Path,
    benchmark_variables: list[str],
    independent_variables: list[str],
    outputs: dict[str, Path],
    case_scores: pd.DataFrame,
    event_scores: pd.DataFrame,
    project_scores: pd.DataFrame,
    status: str | None = None,
) -> Path:
    out = results_dir / "manifest.json"
    _ensure_parent(out)
    payload: dict[str, Any] = {
        "project_dir": str(project_dir),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_variables": benchmark_variables,
        "independent_variables": independent_variables,
        "case_rows": int(len(case_scores)),
        "event_rows": int(len(event_scores)),
        "project_rows": int(len(project_scores)),
        "outputs": {name: str(path) for name, path in outputs.items()},
        "caveat": (
            "Observation-based benchmark outputs. "
            "Station update streams distinguish assimilated, deliberately withheld and other unused observations where participation is known. "
            "These results do not replace future holdout, LOOCV, or OSSE validation."
        ),
    }
    if status is not None:
        payload["status"] = status
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
