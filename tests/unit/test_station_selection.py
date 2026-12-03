from datetime import datetime

import numpy as np
import pytest

from openamundsen_da.methods.pf.station_selection import StationCandidate, select_stations
from openamundsen_da.util.station_da import StationTransferConfig, StationTransferTaper


def _station(sid, forecasts, *, local=False, ll=None, distance=1.0):
    forecasts = np.asarray(forecasts, dtype=float)
    # A zero snow-depth observation with unit observation error.
    ll = -0.5 * forecasts**2 if ll is None else np.array(ll, dtype=float)
    return StationCandidate(sid, local, forecasts, ll, distance)


def _select(stations, unit, *, policy="background_correlation", cutoff=0.0, prior=None, **options):
    log_prior = np.full(len(unit), -np.log(len(unit))) if prior is None else np.log(prior)
    return select_stations(
        stations, np.asarray(unit), log_prior, StationTransferConfig(policy, cutoff, **options),
        unit_id=7, event_time=datetime(2023, 5, 1),
    )


def _rows(selection):
    return {row["station_id"]: row for row in selection.diagnostics}


@pytest.mark.parametrize(
    ("policy", "selected"),
    [("local_only_if_available", ["local"]), ("local_first", ["local", "negative"]),
     ("background_correlation", ["negative", "local"])],
)
def test_station_selection_rules_share_evidence_and_rank_signed_correlations(policy, selected):
    stations = [_station("local", [0, 0, 1, 0], local=True), _station("negative", [3, 2, 1, 0])]
    result = _select(stations, [0, 1, 2, 3], policy=policy)
    rows = _rows(result)
    used = sorted((sid for sid, row in rows.items() if row["used"]), key=lambda sid: rows[sid]["rank"])
    assert used == selected
    assert rows["negative"]["correlation"] == pytest.approx(-1)
    np.testing.assert_array_equal(result.log_likelihood, sum(s.log_likelihood for s in stations if s.station_id in used))


def test_radius_includes_boundary_protects_host_and_precedes_cap():
    stations = [
        _station("B", [0, 1, 2], distance=8.001), _station("Z", [0, 1, 2], distance=8),
        _station("A", [0, 1, 2], distance=8), _station("host", [3, 3, 3], local=True, distance=17),
    ]
    rows = _rows(_select(stations, [0, 1, 2], policy="local_first", max_stations=2, localization_radius_km=8))
    assert rows["B"]["reason"] == "outside_radius"
    assert rows["Z"]["eligible"] and rows["Z"]["reason"] == "max_stations"
    assert rows["A"]["used"] and rows["A"]["rank"] == 2
    assert rows["host"]["used"] and rows["host"]["rank"] == 1
    assert rows["host"]["correlation_reason"] == "flat_station_forecast"


@pytest.mark.parametrize("policy", ["local_first", "local_only_if_available"])
def test_protected_local_cap_reports_accepted_station_ids(policy):
    stations = [_station(sid, [1, 2], local=True) for sid in ("B", "A")]
    with pytest.raises(ValueError, match=r"unit 7.*2023-05-01.*A, B.*max_stations=1"):
        _select(stations, [1, 2], policy=policy, max_stations=1)


@pytest.mark.parametrize(
    ("forecasts", "unit", "reason"),
    [([0.1] * 3, [0, 1, 2], "flat_station_forecast"), ([0, 1, 2], [0.1] * 3, "flat_unit_forecast"),
     ([0.1] * 3, [0.1] * 3, "flat_station_and_unit_forecasts"),
     ([1, 2, 3], [0, np.nan, 2], "invalid_unit_forecast"),
     ([1, 2, 3], [0, -1, 2], "invalid_unit_forecast"),
     ([1, 2, 3], [0, np.inf, 2], "invalid_unit_forecast")],
)
def test_undefined_correlations_are_excluded_but_protected_local_update_survives(forecasts, unit, reason):
    host = _station("host", forecasts, local=True)
    station = _station("external", forecasts)
    ranked = _select([station, host], unit)
    assert ranked.log_likelihood is None
    assert all(r["reason"] == reason and r["correlation"] is None for r in ranked.diagnostics)
    np.testing.assert_array_equal(_select([station, host], unit, policy="local_first").log_likelihood, host.log_likelihood)


def test_cutoffs_are_strict_and_taper_is_sign_symmetric_and_external_only():
    unit = [0, 1, 2, 3]
    stations = [
        _station("A", [0, 0, 1, 0]), _station("B", [1, 1, 0, 1]),
        _station("host", [0, 0, 1, 0], local=True), _station("zero", [0, 1, 1, 0]),
    ]
    plain = _select(stations, unit)
    r = _rows(plain)["A"]["correlation"]
    excluded = _select(stations, unit, cutoff=r)
    assert not any(row["used"] for row in excluded.diagnostics)
    assert _rows(plain)["zero"]["correlation"] == 0
    assert not _rows(plain)["zero"]["eligible"]
    tapered = _select(stations, unit, cutoff=0.1, taper=StationTransferTaper(0.65, 8))
    rows = _rows(tapered)
    sd = 8 ** (((0.65 - r) / 0.55) ** 2)
    for sid in ["A", "B"]:
        assert rows[sid]["taper_sd_multiplier"] == pytest.approx(sd)
        assert rows[sid]["likelihood_strength"] == pytest.approx(1 / sd**2)
    assert rows["host"]["likelihood_strength"] == 1
    np.testing.assert_allclose(tapered.log_likelihood,
                               (stations[0].log_likelihood + stations[1].log_likelihood) / sd**2
                               + stations[2].log_likelihood)
    for taper in (StationTransferTaper(0.65, 1), StationTransferTaper(r, 8)):
        np.testing.assert_array_equal(_select(stations, unit, taper=taper).log_likelihood, plain.log_likelihood)


def test_selection_ess_restarts_from_prior_and_protected_local_update_survives_pruning():
    unit = [0, 1, 2]
    host = _station("host", unit, local=True, ll=[0, -1, -3])
    station = _station("external", unit, ll=[0, -1, -3])
    prior = [0.5, 0.3, 0.2]
    protected = _select([host, station], unit, prior=prior, policy="local_first", ess_target_ratio=0.9)
    rows = _rows(protected)
    assert rows["external"]["reason"] == "ess_pruned"
    assert rows["host"]["used"]
    np.testing.assert_array_equal(protected.log_likelihood, host.log_likelihood)
    weights = prior * np.exp(host.log_likelihood)
    assert rows["host"]["final_ess"] == pytest.approx(weights.sum()**2 / (weights @ weights))
    assert rows["host"]["final_ess"] < rows["host"]["selection_ess_target"]


def test_changing_only_prior_preserves_correlation_and_changes_ess_pruning():
    unit = [0, 1, 2]
    stations = [_station(sid, unit, ll=[0, -1, -2]) for sid in ["B", "A"]]
    result1 = _rows(_select(stations, unit, prior=[0.02, 0.12, 0.86], ess_target_ratio=0.6))
    result2 = _rows(_select(stations, unit, prior=[0.8, 0.15, 0.05], ess_target_ratio=0.6))
    assert result1["A"]["correlation"] == result2["A"]["correlation"]
    assert result1["B"]["used"] and result2["B"]["reason"] == "ess_pruned"
    assert result2["A"]["reason"] == "selection_ess_unattainable"


@pytest.mark.parametrize("ratio", [0.95, 1.0])
def test_last_station_reaches_target_between_two_failing_endpoints(ratio):
    st = _station("external", [1, 2], ll=[-np.log(81), 0])
    result = _select([st], [1, 2], prior=[0.9, 0.1], ess_target_ratio=ratio)
    row = result.diagnostics[0]
    assert row["prior_ess"] < 2 * ratio and row["initial_ess"] < 2 * ratio
    assert row["reason"] == "ess_inflated"
    expected_odds = (1 - np.sqrt(1 / ratio - 1)) / (1 + np.sqrt(1 / ratio - 1))
    strength = np.log(9 / expected_odds) / np.log(81)
    assert row["likelihood_strength"] == pytest.approx(strength)
    assert row["ess_variance_multiplier"] == pytest.approx(1 / strength)
    assert row["final_ess"] == pytest.approx(2 * ratio)
    np.testing.assert_allclose(result.log_likelihood, st.log_likelihood * strength)


def test_unattainable_or_only_zero_strength_skips_unit_and_carries_prior():
    st = _station("external", [1, 2], ll=[0, -4])
    for prior, ratio in [([0.9, 0.1], 0.8), ([0.5, 0.5], 1), ([0.75, 0.25], 0.8)]:
        result = _select([st], [1, 2], prior=prior, ess_target_ratio=ratio)
        row = result.diagnostics[0]
        assert result.log_likelihood is None and result.reason == "selection_ess_unattainable"
        assert not row["used"] and row["k"] == 0 and row["likelihood_strength"] == 0
        assert row["final_ess"] == row["prior_ess"]


def test_no_active_station_records_empty_update_and_unequal_prior():
    result = _select([], [0, 1, 2], prior=[0.4, 0.4, 0.2])
    assert result.reason == "no_active_station" and result.log_likelihood is None
    row, = result.diagnostics
    assert not row["used"] and row["k"] == 0 and row["initial_ess"] is None
    assert row["final_ess"] == pytest.approx(1 / 0.36)


def test_last_station_selects_strongest_of_two_distinct_ess_peaks():
    # The dominant member changes twice, first at strength 0.15 and again at 0.75.
    st = _station("external", [1, 2, 3], ll=[-200, -100, 0])
    prior = np.exp([0, -15, -90])
    result = _select([st], [1, 2, 3], prior=prior / prior.sum(), ess_target_ratio=1.99 / 3)
    row = result.diagnostics[0]
    assert 0.75 < row["likelihood_strength"] < 0.76
    assert row["final_ess"] == pytest.approx(1.99)


def test_taper_and_last_external_variance_inflation_are_diagnosed_separately():
    forecasts = [0, 0, 1, 0]
    st = _station("external", forecasts, ll=[0, 0, -80, 0])
    result = _select([st], [0, 1, 2, 3], taper=StationTransferTaper(0.65, 2), ess_target_ratio=0.97)
    row = result.diagnostics[0]
    assert row["taper_sd_multiplier"] > 1 and row["ess_variance_multiplier"] > 1
    assert row["likelihood_strength"] == pytest.approx(1 / (row["taper_sd_multiplier"]**2 * row["ess_variance_multiplier"]))
    assert row["final_ess"] == pytest.approx(4 * 0.97)
    np.testing.assert_array_equal(result.log_likelihood, st.log_likelihood * row["likelihood_strength"])


def test_ranked_host_can_be_pruned_and_is_never_tapered_or_inflated():
    st = _station("host", [0, 2], local=True)
    result = _select([st], [0, 2], taper=StationTransferTaper(0.99, 8), ess_target_ratio=0.9)
    row = result.diagnostics[0]
    assert row["eligible"] and not row["used"] and row["reason"] == "ess_pruned"
    assert row["taper_sd_multiplier"] == row["ess_variance_multiplier"] == 1
    assert result.log_likelihood is None


def test_separate_station_selection_and_resampling_thresholds():
    st = _station("A", [0, 1, 2], ll=np.log([0.65, 0.30, 0.05]))
    result = _select([st], [0, 1, 2], ess_target_ratio=0.60)
    row = result.diagnostics[0]
    assert 0.60 * 3 < row["final_ess"] < 0.70 * 3
    assert row["used"] and row["likelihood_strength"] == 1


def test_tiny_but_nonzero_forecast_spread_has_a_defined_correlation():
    st = _station("external", [0.0, 1e-300, 2e-300], ll=[0, -1, -2])
    result = _select([st], [2e-300, 1e-300, 0.0])
    assert result.diagnostics[0]["correlation"] == -1


@pytest.mark.parametrize("bad_model", [[0, 1], [0, -1, 2], [0, np.inf, 2], [0, np.nan, 2]])
def test_invalid_accepted_station_forecast_is_a_hard_input_error(bad_model):
    with pytest.raises(ValueError, match="accepted station external"):
        _select([_station("external", bad_model)], [0, 1, 2])
