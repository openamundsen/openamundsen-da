"""Identify the station readings used in completed updates or reserved by the planner."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from math import isclose, isfinite
from typing import TYPE_CHECKING

import pandas as pd

from openamundsen_da.manifests import load_manifest
from openamundsen_da.methods.pf.terrain_analysis import terrain_analysis_paths
from openamundsen_da.planner.selection import station_ids
from openamundsen_da.util.da_observables import station_diagnostics_csv_name, weights_csv_name

if TYPE_CHECKING:
    from openamundsen_da.benchmark.extract.cases import AnalysisEventContext


def _utc_time(stamp, zone) -> pd.Timestamp:
    stamp = pd.Timestamp(stamp)
    return (stamp.tz_localize(zone) if stamp.tz is None else stamp).tz_convert("UTC")


def _accepted_stations(evidence: pd.DataFrame, diagnostics: pd.DataFrame, spatial: bool) -> set[str] | None:
    if evidence.empty:
        return None
    if {"accepted", "source"} <= set(evidence):
        flags = evidence["accepted"]
        if not flags.isin([True, False]).all():
            return None
        accepted = evidence.loc[flags.eq(True)]
        if "log_likelihood" not in accepted:
            return None
        likelihoods = pd.to_numeric(accepted["log_likelihood"], errors="coerce")
        sources = accepted["source"]
        if not likelihoods.map(isfinite).all() or sources.isna().any() or sources.eq("").any():
            return None
        return {part.strip().lower() for source in sources for part in str(source).split(";")}

    # Older domain-wide filters evaluated every station in their diagnostics. Reconcile
    # their full station/member table with the contributor count in the event weights.
    if spatial or "accepted" in evidence or not {"n_stations", "member_id"} <= set(evidence):
        return None
    if not {"member_id", "station_id", "log_likelihood"} <= set(diagnostics) or diagnostics.empty:
        return None
    ids = set(diagnostics["station_id"])
    if (
        not ids or not evidence["n_stations"].eq(len(ids)).all()
        or set(diagnostics["member_id"]) != set(evidence["member_id"])
        or diagnostics.duplicated(["member_id", "station_id"]).any()
        or len(diagnostics) != len(evidence) * len(ids)
        or not pd.to_numeric(diagnostics["log_likelihood"], errors="coerce").map(isfinite).all()
    ):
        return None
    return ids


Sample = tuple[str, str, tuple[pd.Timestamp, ...]]


@dataclass
class StationRoles:
    """Index the exact source times, including both readings used for an interpolated value."""

    zone: object
    used: dict[Sample, float | None] = field(default_factory=dict)
    withheld: set[Sample] = field(default_factory=set)
    # A missing entry means no complete list of contributing station IDs survived.
    contributors: dict[tuple[str, date], set[str]] = field(default_factory=dict)
    timed: set[tuple[str, date, str]] = field(default_factory=set)
    legacy_values: dict[tuple[str, str, pd.Timestamp], float] = field(default_factory=dict)

    def add_event(self, ctx: AnalysisEventContext, *, spatial: bool) -> None:
        directory = ctx.step_dir / "assim"
        if spatial:
            _, path, manifest_path = terrain_analysis_paths(ctx.step_dir)
            manifest = load_manifest(manifest_path)
            if manifest is None or manifest.get("event_key") != f"{ctx.event_date}:{ctx.variable}":
                return
        else:
            path = directory / weights_csv_name(ctx.variable, ctx.assimilation_dt)
        if not path.is_file():
            return
        evidence = pd.read_csv(path, dtype={"source": str}, keep_default_na=False)
        path = directory / station_diagnostics_csv_name(ctx.variable, ctx.assimilation_dt)
        diagnostics = (
            pd.read_csv(path, dtype={"station_id": str, "obs_source_values": str}, keep_default_na=False)
            if path.is_file() else pd.DataFrame()
        )
        if "station_id" in diagnostics:
            diagnostics["station_id"] = diagnostics["station_id"].str.strip().str.lower()
        accepted = _accepted_stations(evidence, diagnostics, spatial)
        if accepted is None:
            return
        self.contributors[ctx.variable, ctx.event_date] = accepted
        if not {"station_id", "matched_obs_time", "obs_value"} <= set(diagnostics):
            return
        for station, group in diagnostics.loc[diagnostics["station_id"].isin(accepted)].groupby("station_id"):
            fields = ["matched_obs_time", "obs_value"]
            fields.extend(col for col in ("obs_source_times", "obs_source_values") if col in group)
            readings = group[fields].drop_duplicates()
            if len(readings) != 1:
                continue
            row = readings.iloc[0]
            value = pd.to_numeric(row.obs_value, errors="coerce")
            if not isfinite(value):
                continue
            if row.get("obs_source_times"):
                times = tuple(_utc_time(t, self.zone) for t in row.obs_source_times.split("|"))
                self.used[ctx.variable, station, times] = value
                if len(times) > 1:
                    values = (tuple(map(float, row.obs_source_values.split("|"))) if row.get("obs_source_values")
                              else (None,) * len(times))
                    for stamp, source_value in zip(times, values, strict=True):
                        self.used[ctx.variable, station, (stamp,)] = source_value
                self.timed.add((ctx.variable, ctx.event_date, station))
            elif row.matched_obs_time:
                # Archived diagnostics report the matched scalar, but do not identify
                # the individual source readings of a symmetric interpolation.
                self.legacy_values[ctx.variable, station, pd.Timestamp(row.matched_obs_time)] = value

    def add_reservations(self, rows: list[dict]) -> None:
        for row in rows:
            reserved = station_ids(row)
            for record in str(row.get("station_source_times") or "").split("|"):
                station, _, source = record.partition("=")
                if station not in reserved or not source:
                    continue
                times = tuple(_utc_time(t, self.zone) for t in source.split(","))
                self.withheld.add((row["variable"], station, times))
                self.withheld.update((row["variable"], station, (stamp,)) for stamp in times)

    def stream(
        self, variable: str, station: str, timestamp: pd.Timestamp, source_times: tuple[pd.Timestamp, ...],
        source_values: tuple[float, ...], obs_value: float, day: date, fallback: str,
    ) -> str:
        times = tuple(_utc_time(t, self.zone) for t in source_times)
        key = (variable, station, times)
        if key in self.used:
            stored = self.used[key]
            if stored is None or not isclose(stored, obs_value, rel_tol=1e-14, abs_tol=1e-15):
                return "unknown"
            for stamp, value in zip(times, source_values, strict=True):
                endpoint = self.used.get((variable, station, (stamp,)))
                if endpoint is not None and not isclose(endpoint, value, rel_tol=1e-14, abs_tol=1e-15):
                    return "unknown"
            return "assimilation_fit"
        # Older PF output stored the observed wall-clock time without a timezone.
        legacy = self.legacy_values.get((variable, station, timestamp.tz_localize(None)))
        if len(times) == 1 and legacy is not None and isclose(legacy, obs_value, rel_tol=1e-14, abs_tol=1e-15):
            return "assimilation_fit"
        if key in self.withheld:
            return "withheld"
        if fallback != "assimilation_fit":
            return fallback
        accepted = self.contributors.get((variable, day))
        if accepted is None or (station in accepted and (variable, day, station) not in self.timed):
            return "unknown"
        return "unused"
