import numpy as np
import pandas as pd
import pytest

from openamundsen_da.methods.pf.ensemble_diversity import terrain_diversity
from openamundsen_da.methods.pf.terrain_analysis import analyze_terrain_event, load_terrain_analysis
from openamundsen_da.util.stats import effective_sample_size


def _update(path, likelihoods, *, previous=None, threshold=1.0, members=("001", "002")):
    evidence = pd.DataFrame([
        {
            "unit_id": unit, "member_id": member, "accepted": likelihood is not None,
            "reason": "accepted" if likelihood is not None else "no_observations",
            "log_likelihood": np.log(likelihood[i]) if likelihood is not None else np.nan,
        }
        for unit, likelihood in enumerate(likelihoods, start=1)
        for i, member in enumerate(members)
    ])
    return analyze_terrain_event(
        step_dir=path, previous_step_dir=previous, member_ids=members, unit_ids=evidence.unit_id.unique(),
        evidence=evidence, event_key=path.name, seed=3, ess_threshold=threshold,
    )


def _states(analysis, swe):
    states = analysis[["unit_id", "member_id"]].copy()
    states["swe_mm"] = swe
    states["snow_depth_m"] = states["swe_mm"] / 100
    return states


def test_paired_spreads_and_median_of_within_unit_changes(tmp_path):
    previous, current = tmp_path / "previous", tmp_path / "current"
    _update(previous, [[9, 1], [1, 1], [9, 1], [9, 1]])
    analysis = _update(current, [[1, 9], [1, 1], [1, 9], None], previous=previous)
    # Prior spreads of 30, 40 and 36 mm change by +20, 0 and +24 mm in the accepted units.
    states = _states(analysis, [0, 100, 0, 80, 0, 120, 0, 100])
    units, summary = terrain_diversity(analysis, states)
    np.testing.assert_allclose(units.prior_swe_sd_mm, [30, 40, 36, 30])
    np.testing.assert_allclose(units.posterior_swe_sd_mm, [50, 40, 60, 30])
    np.testing.assert_allclose(units.prior_snow_depth_sd_m, [.3, .4, .36, .3])
    np.testing.assert_allclose(units.posterior_snow_depth_sd_m, [.5, .4, .6, .3])
    np.testing.assert_allclose(units.delta_swe_sd_mm, [20, 0, 24, 0])
    assert units.accepted.to_list() == [True, True, True, False]
    assert units.reason.to_list() == ["accepted", "accepted", "accepted", "no_observations"]
    assert not units.resampled.any()
    assert units.unique_parents.isna().all() and units.retained_parent_fraction.isna().all()
    assert summary.loc[0].to_dict() == pytest.approx({
        "accepted_units": 3, "total_units": 4, "median_delta_swe_sd_mm": 20, "median_delta_snow_depth_sd_m": .2,
    })


def test_complete_collapse_distinguishes_weight_ess_retention_and_state_spread(tmp_path):
    members = ["001", "002", "003", "004"]
    analysis = _update(tmp_path / "update", [[1, 1e-100, 1e-100, 1e-100]], threshold=3, members=members)
    units, summary = terrain_diversity(analysis, _states(analysis, [0, 20, 40, 80]))
    row = units.iloc[0]
    assert row.resampled and row.unique_parents == 1 and row.retained_parent_fraction == .25
    assert row.ensemble_size == 4 and row.posterior_ess == 1 and row.posterior_ess_fraction == .25
    assert effective_sample_size(analysis.next_weight) == 4
    assert row.prior_swe_sd_mm == pytest.approx(np.std([0, 20, 40, 80]))
    # The low-weight original states still contribute before any parent is copied.
    assert row.posterior_swe_sd_mm == pytest.approx(np.sqrt(8400e-100), rel=1e-12, abs=0)
    assert summary.at[0, "median_delta_swe_sd_mm"] == pytest.approx(-row.prior_swe_sd_mm)


def test_zero_coverage_and_identical_states(tmp_path):
    analysis = _update(tmp_path / "current", [None, None], members=["001", "002", "003"])
    units, summary = terrain_diversity(analysis, _states(analysis, [.17] * 6))
    assert (units.posterior_ess == 3).all() and (units.posterior_ess_fraction == 1).all()
    assert (units.prior_swe_sd_mm == 0).all() and (units.posterior_snow_depth_sd_m == 0).all()
    assert (units.delta_swe_sd_mm == 0).all() and (units.delta_snow_depth_sd_m == 0).all()
    assert summary.at[0, "accepted_units"] == 0 and summary.at[0, "total_units"] == 2
    assert pd.isna(summary.at[0, "median_delta_swe_sd_mm"]) and pd.isna(summary.at[0, "median_delta_snow_depth_sd_m"])


@pytest.mark.parametrize("parents", [
    [1, 1, 2, 3, 3, 3, 8, 8, 9, 9, 9, 9, 9, 16, 16, 16],
    [1, 2, 3, 1, 3, 3, 8, 8, 9, 9, 9, 9, 9, 16, 16, 16],
])
def test_croco_parent_retention_before_and_after_slot_reordering(tmp_path, parents):
    # The parent vectors are the 16-particle example in Cluzet et al. (2021), Appendix B2.
    members = [str(i) for i in range(1, 17)]
    analysis = _update(tmp_path / "update", [[10] + [1] * 15], threshold=16, members=members)
    analysis["source_member_id"] = list(map(str, parents))
    units, _ = terrain_diversity(analysis, _states(analysis, np.arange(16)))
    assert units.at[0, "unique_parents"] == 6 and units.at[0, "retained_parent_fraction"] == 6 / 16


def test_shuffled_analysis_and_state_rows_align_on_both_ids(tmp_path):
    path = tmp_path / "update"
    analysis = _update(path, [[1, 2, 7], [4, 1, 5]], members=["001", "002", "003"])
    states = _states(analysis, [12, 0, 45, 50, 40, 0])
    expected, _ = terrain_diversity(analysis, states)
    units, _ = terrain_diversity(
        load_terrain_analysis(path).sample(frac=1, random_state=8), states.sample(frac=1, random_state=1),
    )
    pd.testing.assert_frame_equal(units, expected)
    assert units.loc[0, "posterior_swe_sd_mm"] == pytest.approx(np.sqrt(.1 * 12**2 + .7 * 45**2 - 32.7**2))


@pytest.mark.parametrize("invalid", ["missing", "extra", "duplicate", "wrong_member", "nonfinite"])
def test_invalid_state_inputs_fail(tmp_path, invalid):
    analysis = _update(tmp_path / "current", [[1, 2]])
    states = _states(analysis, [10, 20])
    if invalid == "missing":
        states = states.iloc[:1]
    elif invalid == "extra":
        states = pd.concat([states, states.iloc[[0]].assign(unit_id=2)])
    elif invalid == "duplicate":
        states = pd.concat([states, states.iloc[[0]]])
    elif invalid == "wrong_member":
        states.loc[0, "member_id"] = "alien"
    else:
        states.loc[1, "snow_depth_m"] = np.nan
    with pytest.raises(ValueError, match="every unit and member|duplicate keys|finite"):
        terrain_diversity(analysis, states)
