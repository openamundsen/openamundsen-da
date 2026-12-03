"""Analytic reference cases for complete-trajectory batch weights."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from openamundsen_da.manifests import load_manifest, sha256_file
from openamundsen_da.methods.pbs.evidence import analyze_batch, dated_evidence
from openamundsen_da.util.da_events import AssimilationEvent


MEMBERS = ["member_001", "member_002"]


def _event(day, variable, data):
    rows = []
    for unit_id, contributions in data.items():
        for member, value in zip(MEMBERS, contributions, strict=True):
            row = {
                "member_id": member, "accepted": value is not None,
                "reason": "accepted" if value is not None else "insufficient_coverage",
                "log_likelihood": np.nan if value is None else value,
            }
            if unit_id is not None:
                row["unit_id"] = unit_id
            rows.append(row)
    event = AssimilationEvent(date(2024, 4, day), variable, "TEST", source_id=f"source_{day}")
    return dated_evidence(event, pd.DataFrame(rows).sample(frac=1, random_state=day))


def test_dated_likelihood_ratios_two_and_three_give_six_to_one(tmp_path):
    scf = _event(1, "scf", {None: [np.log(2), 0]})
    station = _event(2, "station_hs", {None: [np.log(3), 0]})
    params = dict(output_dir=tmp_path, unit_ids=None, member_ids=MEMBERS)
    weights = analyze_batch(**params, events=[station, scf])
    assert weights.member_id.tolist() == MEMBERS
    np.testing.assert_array_equal(weights.unit_id, [0, 0])
    np.testing.assert_allclose(weights.log_likelihood, [np.log(6), 0])
    np.testing.assert_allclose(weights.weight, [6 / 7, 1 / 7])
    np.testing.assert_allclose(np.exp(weights.log_weight), weights.weight)
    np.testing.assert_allclose(weights.prior_weight, [.5, .5])
    np.testing.assert_allclose(weights.ess, 49 / 37)
    np.testing.assert_allclose(weights.ess_ratio, 49 / 74)
    np.testing.assert_array_equal(weights.accepted_dates, [2, 2])

    evidence = pd.read_csv(tmp_path / "evidence.csv")
    assert evidence.date.tolist() == ["2024-04-01"] * 2 + ["2024-04-02"] * 2
    assert evidence.variable.tolist() == ["scf"] * 2 + ["station_hs"] * 2
    assert evidence.source_id.tolist() == ["source_1"] * 2 + ["source_2"] * 2
    manifest = load_manifest(tmp_path / "analysis_manifest.json")
    assert manifest["sha256"] == {p: sha256_file(tmp_path / p) for p in ("evidence.csv", "weights.csv")}
    replay = analyze_batch(**params, events=[scf, station])
    pd.testing.assert_frame_equal(replay, weights)


def test_unit_weights_are_local_and_an_unobserved_unit_keeps_equal_weights(tmp_path):
    # Unit 1's first date underflows in linear space but its second date recovers the first member.
    first = _event(1, "scf", {1: [-901, 0], 2: [0, np.log(3)], 3: [None, None]})
    second = _event(2, "station_hs", {1: [0, -903], 2: [None, None], 3: [None, None]})
    weights = analyze_batch(output_dir=tmp_path, unit_ids=[3, 1, 2], member_ids=MEMBERS, events=[first, second])
    one = weights.query("unit_id == 1")
    two = weights.query("unit_id == 2")
    three = weights.query("unit_id == 3")
    np.testing.assert_allclose(one.weight, np.array([np.exp(2), 1]) / (np.exp(2) + 1))
    np.testing.assert_allclose(two.weight, [.25, .75])
    np.testing.assert_array_equal(three.weight, three.prior_weight)
    assert three.ess.eq(2).all() and three.ess_ratio.eq(1).all()
    assert set(three.status) == {"no_observations"}
    assert weights.accepted_dates.tolist() == [2, 2, 1, 1, 0, 0]
    saved = pd.read_csv(tmp_path / "evidence.csv")
    assert set(saved.loc[~saved.accepted, "reason"]) == {"insufficient_coverage"}
    assert saved.loc[~saved.accepted, "log_likelihood"].isna().all()


def test_common_likelihood_offset_does_not_hide_another_dates_information(tmp_path):
    first = _event(1, "scf", {None: [-1e19, -1e19]})
    second = _event(2, "station_hs", {None: [np.log(2), 0]})
    weights = analyze_batch(output_dir=tmp_path, unit_ids=None, member_ids=MEMBERS, events=[first, second])
    np.testing.assert_allclose(weights.weight, [2 / 3, 1 / 3])


def test_opposing_extreme_likelihoods_preserve_a_weaker_intervening_observation(tmp_path):
    events = [
        _event(1, "scf", {None: [-1e19, 0]}),
        _event(2, "station_hs", {None: [np.log(3), 0]}),
        _event(3, "scf", {None: [0, -1e19]}),
    ]
    weights = analyze_batch(output_dir=tmp_path, unit_ids=None, member_ids=MEMBERS, events=events)
    np.testing.assert_allclose(weights.weight, [.75, .25])


@pytest.mark.parametrize("unit_ids", [None, [1, 3]])
def test_window_without_events_keeps_prior_and_writes_readable_evidence(tmp_path, unit_ids):
    result = analyze_batch(output_dir=tmp_path, unit_ids=unit_ids, member_ids=MEMBERS, events=[])
    assert set(result.status) == {"no_observations"}
    assert set(result.accepted_dates) == {0}
    assert set(result.ess_ratio) == {1}
    np.testing.assert_array_equal(result.weight, result.prior_weight)
    assert pd.read_csv(tmp_path / "evidence.csv").empty


def test_repeated_dates_and_partial_member_sets_rejected_before_publication(tmp_path):
    event = _event(1, "scf", {None: [-1, -3]})
    params = dict(output_dir=tmp_path, unit_ids=None, member_ids=MEMBERS)
    for events, error in (([event, event], "Repeated"), ([event.iloc[:1]], "every unit and member")):
        with pytest.raises(ValueError, match=error):
            analyze_batch(**params, events=events)
    assert not list(tmp_path.iterdir())


def test_changed_or_partial_outputs_require_matching_inputs_on_resume(tmp_path):
    params = dict(output_dir=tmp_path, unit_ids=None, member_ids=MEMBERS)
    event = _event(1, "scf", {None: [-1, -3]})
    result = analyze_batch(**params, events=[event])
    manifest = tmp_path / "analysis_manifest.json"
    manifest.unlink()
    (tmp_path / "weights.csv").unlink()
    replay = analyze_batch(**params, events=[event])
    pd.testing.assert_frame_equal(result, replay)
    changed = event.assign(value_obs=.7)
    with pytest.raises(ValueError, match="inputs changed"):
        analyze_batch(**params, events=[changed])
    (tmp_path / "evidence.csv").write_text("truncated")
    with pytest.raises(ValueError, match="hash mismatch"):
        analyze_batch(**params, events=[event])
    analyze_batch(**params, events=[changed], overwrite=True)
    assert set(pd.read_csv(tmp_path / "evidence.csv").value_obs) == {.7}
