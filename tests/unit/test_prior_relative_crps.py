"""Verify prior-relative CRPS across stations, update dates and verification streams."""

from __future__ import annotations

from dataclasses import replace
from math import sqrt
from pathlib import Path

import pandas as pd
import pytest

from openamundsen_da.benchmark.cases import RawBenchmarkCase
from openamundsen_da.benchmark.metrics import aggregate_scores, build_case_scores, enrich_case_scores


PROJECT_KEYS = ("score_set", "variable", "stream")
EVENT_KEYS = (*PROJECT_KEYS, "step_name", "timestamp", "date")


def _station_case(station: str, prior: float, posterior: float) -> RawBenchmarkCase:
    # For two members separated by d, CRPS at the lower endpoint is d * w_upper**2.
    distance = 4 * max(prior, posterior, 0.01)
    members = (1.0, 1.0 + distance)
    prior_upper = sqrt(prior / distance)
    posterior_upper = sqrt(posterior / distance)
    return RawBenchmarkCase(
        score_set="analysis",
        variable="station_hs",
        stream="assimilation_fit",
        timestamp=pd.Timestamp("2023-02-01"),
        obs_id=station,
        step_name="step_00_init",
        obs_value=1.0,
        open_loop_value=0.5,
        da_informed_values=None,
        prior_values=members,
        prior_weights=(1 - prior_upper, prior_upper),
        posterior_values=members,
        posterior_weights=(1 - posterior_upper, posterior_upper),
    )


def test_two_station_skill_uses_ratio_of_paired_mean_crps(tmp_path: Path) -> None:
    # Station CRPS in centimeters: 1 and 3 before the update, 0.5 and 3 after.
    raw_cases = [_station_case("a", 0.01, 0.005), _station_case("b", 0.03, 0.03)]
    cases = enrich_case_scores(build_case_scores(raw_cases), project_dir=tmp_path, setup_dir=tmp_path)
    posterior = cases.loc[cases["representation"] == "posterior"].set_index("obs_id")
    assert posterior.loc["a", "crpss_vs_prior"] == pytest.approx(0.5)
    assert posterior.loc["b", "crpss_vs_prior"] == pytest.approx(0.0)
    assert cases.loc[cases["representation"] != "posterior", "crpss_vs_prior"].isna().all()

    for group_keys in (EVENT_KEYS, PROJECT_KEYS):
        summary = aggregate_scores(cases, group_cols=group_keys).set_index("representation")
        row = summary.loc["posterior"]
        assert row["n_crps_pairs"] == 2
        assert row["prior_crps_paired"] == pytest.approx(0.020)
        assert row["posterior_crps_paired"] == pytest.approx(0.0175)
        assert row["crpss_vs_prior"] == pytest.approx(0.125)
        assert row["crpss"] == pytest.approx(1.0 - 0.0175 / 0.5)
        assert summary.loc[["open_loop", "prior"], "crpss_vs_prior"].isna().all()


def test_member_probabilities_determine_crps_rmse_and_signed_bias() -> None:
    first = replace(
        _station_case("a", 0, 0),
        obs_value=0.0,
        prior_values=(0.0, 4.0),
        prior_weights=(0.25, 0.75),
        posterior_values=(0.0, 4.0),
        posterior_weights=(0.75, 0.25),
    )
    second = replace(first, obs_id="b", obs_value=4.0, posterior_weights=(0.5, 0.5))
    cases = build_case_scores([first, second])
    # At either endpoint of [0, 4], CRPS is 4 times the squared mass at the opposite endpoint.
    summary = aggregate_scores(cases, group_cols=PROJECT_KEYS).set_index("representation")
    prior, posterior = summary.loc["prior"], summary.loc["posterior"]
    assert prior["crps"] == pytest.approx((2.25 + 0.25) / 2)
    assert posterior["crps"] == pytest.approx((0.25 + 1.0) / 2)
    assert posterior["crpss_vs_prior"] == pytest.approx(0.5)
    # Member-weighted means give prior errors (+3, -1) and posterior errors (+1, -2).
    assert prior["rmse"] == pytest.approx(sqrt(5))
    assert prior["bias"] == pytest.approx(1.0)
    assert posterior["rmse"] == pytest.approx(sqrt(2.5))
    assert posterior["bias"] == pytest.approx(-0.5)


def test_dates_streams_and_zero_prior_keep_their_own_reference(tmp_path: Path) -> None:
    first = _station_case("a", 0, 0)
    second = replace(
        _station_case("a", 0.03, 0.015),
        timestamp=pd.Timestamp("2023-02-02"),
        step_name="step_01",
    )
    held_out = replace(_station_case("b", 0.01, 0.02), stream="independent")
    continuous = replace(first, score_set="continuous", da_informed_values=(1.0,))
    cases = enrich_case_scores(
        build_case_scores([first, second, held_out, continuous]),
        project_dir=tmp_path,
        setup_dir=tmp_path,
    )
    assert cases.loc[cases["score_set"] == "continuous", "crpss_vs_prior"].isna().all()
    posterior = cases.loc[cases["representation"] == "posterior"].set_index(["stream", "date"])
    events = aggregate_scores(cases, group_cols=EVENT_KEYS)
    posterior_events = events.loc[events["representation"] == "posterior"].set_index(["stream", "date"])
    for table in (posterior, posterior_events):
        assert pd.isna(table.loc[("assimilation_fit", "2023-02-01"), "crpss_vs_prior"])
        assert table.loc[("assimilation_fit", "2023-02-02"), "crpss_vs_prior"] == pytest.approx(0.5)
        assert table.loc[("independent", "2023-02-01"), "crpss_vs_prior"] == pytest.approx(-1.0)

    project = aggregate_scores(cases, group_cols=PROJECT_KEYS)
    posterior_project = project.loc[project["representation"] == "posterior"].set_index("stream")
    assert posterior_project.loc["assimilation_fit", "n_crps_pairs"] == 2
    assert posterior_project.loc["assimilation_fit", "crpss_vs_prior"] == pytest.approx(0.5)
    assert posterior_project.loc["independent", "crpss_vs_prior"] == pytest.approx(-1.0)
    assert project.loc[project["score_set"] == "continuous", "crpss_vs_prior"].isna().all()


def test_only_complete_finite_eligible_pairs_contribute_to_skill() -> None:
    cases = build_case_scores(
        [
            _station_case("paired", 1, 0.5),
            _station_case("missing", 5, 4),
            _station_case("nonfinite", 8, 3),
            _station_case("excluded", 6, 9),
        ]
    )
    posterior = cases["representation"] == "posterior"
    cases.loc[(cases["obs_id"] == "missing") & posterior, "prior_case_crps"] = float("nan")
    cases.loc[(cases["obs_id"] == "nonfinite") & posterior, "crps"] = float("inf")
    cases["exclude_from_non_sigma_scores"] = cases["obs_id"] == "excluded"
    summary = aggregate_scores(cases, group_cols=PROJECT_KEYS).set_index("representation")
    row = summary.loc["posterior"]
    assert row["n_crps_pairs"] == 1
    assert row["prior_crps_paired"] == pytest.approx(1.0)
    assert row["posterior_crps_paired"] == pytest.approx(0.5)
    assert row["crpss_vs_prior"] == pytest.approx(0.5)
