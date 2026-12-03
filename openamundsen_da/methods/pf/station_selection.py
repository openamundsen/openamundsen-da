"""Station selection for a single terrain unit at a snow-depth analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from openamundsen_da.util.station_da import StationTransferConfig, validate_protected_station_count
from openamundsen_da.util.stats import effective_sample_size, normalize_log_weights


@dataclass(frozen=True)
class StationCandidate:
    """An accepted observation and same-member station predictions in analysis order."""

    station_id: str
    is_local: bool
    forecasts: np.ndarray
    log_likelihood: np.ndarray
    distance_km: float | None = None  # Farthest active unit cell center from the station.


@dataclass(frozen=True)
class StationSelection:
    """Final likelihood-only evidence and decisions for all accepted station candidates."""

    log_likelihood: np.ndarray | None
    reason: str
    diagnostics: list[dict]


def _correlation(station: np.ndarray, unit: np.ndarray) -> tuple[float | None, str]:
    if not np.all(np.isfinite(unit) & (unit >= 0)):
        return None, "invalid_unit_forecast"
    flat_station = station.min() == station.max()
    flat_unit = unit.min() == unit.max()
    if flat_station and flat_unit:
        return None, "flat_station_and_unit_forecasts"
    if flat_station:
        return None, "flat_station_forecast"
    if flat_unit:
        return None, "flat_unit_forecast"
    # Scaling by a power of two preserves the significands, including exact
    # cancellations in the covariance, and avoids overflow/underflow in norms.
    def centered(values: np.ndarray) -> np.ndarray:
        differences = values - values.min()
        exponent = np.frexp(differences.max())[1]
        scaled = np.ldexp(differences, -exponent)
        return scaled - scaled.mean()

    x, y = centered(station), centered(unit)
    value = np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.clip(value, -1.0, 1.0)), ""


def _screen(
    station: StationCandidate, unit: np.ndarray, config: StationTransferConfig, has_local: bool,
) -> dict:
    forecasts = np.asarray(station.forecasts, dtype=float)
    ll = np.asarray(station.log_likelihood, dtype=float)
    if forecasts.shape != unit.shape or not np.all(np.isfinite(forecasts) & (forecasts >= 0)):
        raise ValueError(f"Invalid ensemble forecasts at accepted station {station.station_id}")
    if ll.shape != unit.shape or not np.isfinite(ll).all():
        raise ValueError(f"Invalid log likelihood at accepted station {station.station_id}")
    correlation, undefined_reason = _correlation(forecasts, unit)
    protected = station.is_local and config.selection != "background_correlation"
    reason = ""
    if not station.is_local and config.localization_radius_km is not None:
        if station.distance_km is None or not np.isfinite(station.distance_km) or station.distance_km < 0:
            raise ValueError(f"Missing or invalid whole-unit distance for station {station.station_id}")
        if station.distance_km > config.localization_radius_km:
            reason = "outside_radius"
    if not reason and not protected:
        if correlation is None:
            reason = undefined_reason
        elif abs(correlation) <= config.min_abs_correlation:
            reason = "correlation_at_or_below_minimum"
        elif config.selection == "local_only_if_available" and has_local:
            reason = "local_only_if_available"

    taper_sd = 1.0
    if not reason and not station.is_local and config.taper is not None:
        full = config.taper.full_strength_abs_correlation
        u = max(0.0, (full - abs(correlation)) / (full - config.min_abs_correlation))
        taper_sd = config.taper.max_error_sd_multiplier ** (u * u)
    return {
        "station_id": station.station_id, "is_local": station.is_local, "distance_km": station.distance_km,
        "correlation": correlation, "correlation_reason": undefined_reason, "protected": protected,
        "eligible": not reason, "rank": None, "used": False, "reason": reason,
        "taper_sd_multiplier": taper_sd, "ess_variance_multiplier": 1.0, "likelihood_strength": 0.0,
    }


def _posterior(prior_log: np.ndarray, ll: np.ndarray) -> np.ndarray:
    centered = prior_log + (ll - ll.max())
    return normalize_log_weights(centered - centered.max())


def _meets(ess: float, target: float) -> bool:
    # Same equality tolerance as the shared terrain analysis.
    return ess >= target or np.isclose(ess, target, rtol=2e-15, atol=0)


@dataclass(frozen=True)
class _Trial:
    strength: float
    weights: np.ndarray
    ess: float
    mean_slope: float
    squared_weight_mean_slope: float


def _last_station_strength(prior_log: np.ndarray, ll: np.ndarray, target: float) -> float | None:
    """Find the strongest positive fraction meeting the target, including interior solutions."""
    # A finite log weight still contributes even if its linear weight underflowed.
    supported = np.isfinite(prior_log)
    prior = prior_log[supported]
    slopes = ll[supported] - ll[supported].max()
    if target > prior.size or slopes.min() == 0:
        return None  # The caller already tested full strength.
    if target == prior.size:
        # Maximum ESS is attained only if all supported posterior log weights coincide.
        i, j = int(slopes.argmin()), int(slopes.argmax())
        strength = (prior[i] - prior[j]) / (slopes[j] - slopes[i])
        if 0 < strength <= 1:
            posterior_log = prior + strength * slopes
            rounding = 16 * np.finfo(float).eps * max(1.0, np.max(np.abs(prior)),
                                                       np.max(np.abs(strength * slopes)))
            uniform = np.ptp(posterior_log) <= rounding
            if uniform and _meets(effective_sample_size(_posterior(prior, strength * slopes)), target):
                return float(strength)
        return None

    direction = slopes / abs(slopes.min())

    def trial(strength: float) -> _Trial:
        weights = _posterior(prior, strength * slopes)
        ess = effective_sample_size(weights)
        return _Trial(strength, weights, ess, float(weights @ direction),
                      float((weights * weights) @ direction) * ess)

    # ESS can have several peaks with unequal priors. Search from the strongest
    # end. Each member's log posterior probability is concave in strength, so its
    # minimum on an interval is at an endpoint. This bounds the attainable ESS.
    intervals = [(trial(0), trial(1))]
    while intervals:
        left, right = intervals.pop()
        if _meets(right.ess, target):
            return right.strength
        minimum_weights = np.minimum(left.weights, right.weights)
        if minimum_weights @ minimum_weights > (1 + 4e-15) / target:
            continue
        # The derivative of log ESS is proportional to the difference of the
        # two mean slopes. Each mean grows monotonically with strength.
        if left.mean_slope >= right.squared_weight_mean_slope:
            continue  # Nondecreasing ESS and the right endpoint fails.
        if right.mean_slope <= left.squared_weight_mean_slope:
            if not _meets(left.ess, target) or (left.strength == 0 and _meets(target, left.ess)):
                continue
            # This interval is nonincreasing and contains the target crossing.
            while right.strength - left.strength > 1e-12 * right.strength:
                midpoint = (left.strength + right.strength) / 2
                if not left.strength < midpoint < right.strength:
                    break
                middle = trial(midpoint)
                if _meets(middle.ess, target):
                    left = middle
                else:
                    right = middle
            return left.strength or None
        middle_strength = (left.strength + right.strength) / 2
        if not left.strength < middle_strength < right.strength:
            if left.strength > 0 and _meets(left.ess, target):
                return left.strength
            continue
        middle = trial(middle_strength)
        intervals.extend(((left, middle), (middle, right)))
    return None


def select_stations(
    candidates: Sequence[StationCandidate], unit_forecasts: np.ndarray, prior_log_weights: np.ndarray,
    config: StationTransferConfig, *, unit_id: int, event_time: datetime,
) -> StationSelection:
    """Select station evidence using same-member forecasts and the receiving unit's carried prior.

    Forecasts are in fixed member order. Invalid unit means suppress correlation-based
    selection. Station log likelihoods already incorporate the observation's nominal
    uncertainty and any existing single-station adjustment. Strength scales the Gaussian
    log likelihood up to a constant shared by members.
    """
    prior = np.asarray(prior_log_weights, dtype=float)
    unit = np.asarray(unit_forecasts, dtype=float)
    if prior.ndim != 1 or unit.shape != prior.shape:
        raise ValueError("Unit forecasts and prior log weights require matching member vectors")
    prior_ess = effective_sample_size(normalize_log_weights(prior))
    stations = {s.station_id: s for s in candidates}
    if len(stations) != len(candidates):
        raise ValueError("Duplicate accepted station ID in transfer selection")
    local_station_ids = [s.station_id for s in candidates if s.is_local]
    validate_protected_station_count(config, unit_id=unit_id, event_time=event_time, station_ids=local_station_ids)
    decisions = {sid: _screen(stations[sid], unit, config, bool(local_station_ids)) for sid in sorted(stations)}

    ranked = sorted(
        (sid for sid, row in decisions.items() if row["eligible"]),
        key=lambda sid: (not decisions[sid]["protected"], -abs(decisions[sid]["correlation"] or 0.0), sid),
    )
    selected = ranked[:config.max_stations]
    for rank, sid in enumerate(ranked, 1):
        row = decisions[sid]
        row["rank"] = rank
        if config.max_stations is not None and rank > config.max_stations:
            row["reason"] = "max_stations"
        else:
            row["likelihood_strength"] = (1 / row["taper_sd_multiplier"]) ** 2

    target = None if config.ess_target_ratio is None else config.ess_target_ratio * prior.size
    initial_ess = None
    last_station_ess = None
    evidence = None
    final_ess = prior_ess
    unit_reason = "no_eligible_station"
    while selected:
        evidence = np.sum([np.asarray(stations[sid].log_likelihood) * decisions[sid]["likelihood_strength"]
                           for sid in selected], axis=0)
        final_ess = effective_sample_size(_posterior(prior, evidence))
        if initial_ess is None:
            initial_ess = final_ess
        weakest = selected[-1]
        row = decisions[weakest]
        if target is None or _meets(final_ess, target) or row["protected"]:
            unit_reason = "accepted"
            break
        if len(selected) == 1 and not row["is_local"]:
            last_station_ess = final_ess
            strength = _last_station_strength(prior, evidence, target)
            if strength is not None:
                row["ess_variance_multiplier"] = 1 / strength
                row["likelihood_strength"] *= strength
                evidence = np.asarray(stations[weakest].log_likelihood) * row["likelihood_strength"]
                final_ess = effective_sample_size(_posterior(prior, evidence))
                row["reason"] = "ess_inflated"
                unit_reason = "accepted"
                break
            row["reason"] = "selection_ess_unattainable"
        else:
            row["reason"] = "ess_pruned"
        selected.pop()
        row["likelihood_strength"] = 0.0
        unit_reason = row["reason"]
    if not selected:
        evidence = None
        final_ess = prior_ess
    for sid in selected:
        row = decisions[sid]
        row["used"] = True
        row["reason"] = row["reason"] or "selected"
    if not decisions:
        unit_reason = "no_active_station"
        decisions[""] = {
            "station_id": "", "is_local": False, "distance_km": None, "correlation": None,
            "correlation_reason": "", "protected": False, "eligible": False, "rank": None,
            "used": False, "reason": unit_reason, "taper_sd_multiplier": None,
            "ess_variance_multiplier": None, "likelihood_strength": 0.0,
        }
    for row in decisions.values():
        row.update(prior_ess=prior_ess, initial_ess=initial_ess, last_station_ess=last_station_ess,
                   final_ess=final_ess, selection_ess_target=target, k=len(selected))
    return StationSelection(evidence, unit_reason, list(decisions.values()))
