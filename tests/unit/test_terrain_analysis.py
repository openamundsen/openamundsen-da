from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from openamundsen_da.methods.pf.terrain_analysis import (
    analyze_terrain_event,
    load_terrain_analysis,
    terrain_analysis_paths,
)
from openamundsen_da.util.keyed_rng import keyed_rng
from openamundsen_da.util.stats import systematic_resample


MEMBERS = ["member_001", "member_002", "member_003", "member_004"]


def _evidence(a, b):
    rows = []
    for unit, likelihood in ((1, a), (2, b)):
        for i, member in enumerate(MEMBERS):
            rows.append({
                "unit_id": unit, "member_id": member, "accepted": likelihood is not None,
                "reason": "accepted" if likelihood is not None else "insufficient_valid_area",
                "log_likelihood": np.log(likelihood[i]) if likelihood is not None else np.nan,
                "observed_fraction": 0.0 if likelihood is not None else np.nan,
            })
    return pd.DataFrame(rows)


def _event(step_dir, evidence, *, previous=None, threshold=1.0, **kwargs):
    return analyze_terrain_event(
        step_dir=step_dir, previous_step_dir=previous, member_ids=MEMBERS[::-1], unit_ids=[2, 1],
        evidence=evidence, event_key=step_dir.name, seed=40, ess_threshold=threshold, **kwargs,
    )


def test_local_recursion_keeps_unequal_unobserved_prior_and_updates_zero_observation(tmp_path):
    step1 = tmp_path / "step_01"
    step2 = tmp_path / "step_02"
    first = _event(step1, _evidence([.4, .3, .2, .1], [.9, .06, .03, .01]))
    assert not first["resampled"].any()
    second = _event(step2, _evidence([.1, .2, .3, .4], None), previous=step1, threshold=3.0)
    observed = second[second.unit_id == 1]
    expected = np.array([.04, .06, .06, .04])
    np.testing.assert_allclose(observed.weight, expected / expected.sum())
    assert observed.accepted.all()
    assert not observed.resampled.any()
    observed_evidence = pd.read_csv(terrain_analysis_paths(step2)[1])
    assert (observed_evidence.query("unit_id == 1").observed_fraction == 0).all()
    missing = second[second.unit_id == 2]
    assert missing.posterior_ess.iloc[0] < 3.0
    assert not missing.accepted.any() and not missing.resampled.any()
    assert set(missing.reason) == {"insufficient_valid_area"}
    assert missing.log_likelihood.isna().all()
    assert missing.source_member_id.tolist() == MEMBERS
    np.testing.assert_array_equal(missing.next_weight, first[first.unit_id == 2].weight)
    np.testing.assert_array_equal(missing.next_log_weight, first[first.unit_id == 2].log_weight)


def test_systematic_offspring_counts_preserved_and_surviving_parents_retain_ids(tmp_path):
    step1 = tmp_path / "first"
    evidence = _evidence([.01, .65, .33, .01], [.01, .01, .01, .97])
    frame = _event(step1, evidence.sample(frac=1, random_state=14), threshold=4)
    for unit, result in frame.groupby("unit_id"):
        assert result.resampled.all()
        assert result.member_id.tolist() == MEMBERS
        assert np.all(result.next_weight == 1 / 4)
        sampled = systematic_resample(keyed_rng(40, "terrain_resampling", "first", unit), result.weight)
        parents = result.source_member_id.tolist()
        assert sorted(parents) == sorted(MEMBERS[i] for i in sampled)
        for parent in set(parents):
            assert parents[MEMBERS.index(parent)] == parent
    assert frame.groupby("member_id").source_member_id.nunique().max() == 2
    resumed = _event(step1, evidence, threshold=4)
    pd.testing.assert_frame_equal(frame, resumed)
    next_frame = _event(tmp_path / "second", _evidence(None, None), previous=step1)
    assert np.all(next_frame.prior_weight == 1 / 4)


def test_uniform_weights_at_ess_threshold_skip_resampling(tmp_path):
    # For 30 particles direct evaluation of 1/sum(w**2) rounds below 30.
    members = [f"member_{i:03d}" for i in range(30)]
    evidence = pd.DataFrame({
        "unit_id": 1, "member_id": members, "accepted": True, "reason": "accepted", "log_likelihood": 0,
    })
    result = analyze_terrain_event(
        step_dir=tmp_path / "step", previous_step_dir=None, member_ids=members, unit_ids=[1],
        evidence=evidence, event_key="zero", seed=1, ess_threshold=30,
    )
    assert not result.resampled.any()
    assert result.source_member_id.tolist() == members


def test_underflowed_linear_weights_recover_with_later_evidence(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    evidence = _evidence([1] * 4, None)
    active = evidence.unit_id == 1
    evidence.loc[active, "log_likelihood"] = [0, -900, -900, -900]
    result = _event(first, evidence)
    assert (result.loc[active, "next_weight"].to_numpy() == [1, 0, 0, 0]).all()
    evidence.loc[active, "log_likelihood"] = [-900, 0, 0, 0]
    recovered = _event(second, evidence, previous=first)
    np.testing.assert_allclose(recovered.loc[active, "weight"], .25)


@pytest.mark.parametrize("column,value,error", [
    ("accepted", False, "consistent"),
    ("reason", "different", "consistent"),
    ("log_likelihood", np.nan, "finite"),
    ("member_id", "foreign", "every unit and member"),
    ("unit_id", 9, "every unit and member"),
])
def test_invalid_observation_rows_fail_before_analysis(tmp_path, column, value, error):
    evidence = _evidence([1] * 4, None)
    evidence.loc[0, column] = value
    with pytest.raises(ValueError, match=error):
        _event(tmp_path / "step", evidence)
    assert not terrain_analysis_paths(tmp_path / "step")[2].exists()


def test_input_and_output_integrity_on_resume_and_across_windows(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    evidence = _evidence([.4, .3, .2, .1], None)
    _event(first, evidence)
    _event(second, evidence, previous=first)
    changed = evidence.copy()
    changed.loc[0, "observed_fraction"] = .01
    with pytest.raises(ValueError, match="inputs changed"):
        _event(first, changed)
    _event(first, changed, overwrite=True)
    with pytest.raises(ValueError, match="ancestry changed"):
        load_terrain_analysis(second)
    _event(second, evidence, previous=first, overwrite=True)
    csv_path, evidence_path, _ = terrain_analysis_paths(second)
    for path in (csv_path, evidence_path):
        old = path.read_bytes()
        path.write_bytes(old + b"\n")
        with pytest.raises(ValueError, match="hash mismatch"):
            load_terrain_analysis(second)
        path.write_bytes(old)


@pytest.mark.parametrize("fail_at", ["terrain_analysis.csv", "terrain_analysis_manifest.json"])
def test_resume_interrupted_csv_publication(tmp_path, monkeypatch, fail_at):
    from pathlib import Path
    from openamundsen_da.methods.pf import terrain_analysis

    step = tmp_path / "event"
    reference = tmp_path / "reference" / step.name
    evidence = _evidence([.01, .65, .33, .01], [.01, .01, .01, .97])
    _event(reference, evidence, threshold=4)
    replace = Path.replace

    def stop_replace(staged, destination):
        if destination.name == fail_at:
            raise OSError("interrupted publication")
        return replace(staged, destination)

    def stop_manifest(*args):
        raise OSError("interrupted publication")

    with monkeypatch.context() as patch:
        if fail_at.endswith(".csv"):
            patch.setattr(Path, "replace", stop_replace)
        else:
            patch.setattr(terrain_analysis, "write_manifest_atomic", stop_manifest)
        with pytest.raises(OSError, match="interrupted publication"):
            _event(step, evidence, threshold=4)
    analysis, persisted_evidence, manifest = terrain_analysis_paths(step)
    assert persisted_evidence.is_file()
    assert analysis.is_file() == fail_at.endswith(".json")
    assert not manifest.exists()
    _event(step, evidence, threshold=4)
    for actual, expected in zip(terrain_analysis_paths(step), terrain_analysis_paths(reference), strict=True):
        assert actual.read_bytes() == expected.read_bytes()
    pd.testing.assert_frame_equal(load_terrain_analysis(step), load_terrain_analysis(reference))


def test_uncommitted_csv_mismatch_preserves_surviving_evidence(tmp_path):
    step = tmp_path / "event"
    evidence = _evidence([.4, .3, .2, .1], None)
    analysis, persisted_evidence, manifest = terrain_analysis_paths(step)
    persisted_evidence.parent.mkdir(parents=True)
    persisted_evidence.write_bytes(b"evidence from a different event\n")

    with pytest.raises(ValueError, match="Incomplete terrain analysis differs"):
        _event(step, evidence)
    assert persisted_evidence.read_bytes() == b"evidence from a different event\n"
    assert not analysis.exists() and not manifest.exists()
    _event(step, evidence, overwrite=True)
    assert len(load_terrain_analysis(step)) == len(evidence)


def test_changed_predecessor_after_station_selection_rejected(tmp_path):
    from openamundsen_da.methods.pf.terrain_analysis import load_terrain_prior

    first, second = tmp_path / "first", tmp_path / "second"
    evidence = _evidence([.4, .3, .2, .1], None)
    result = _event(first, evidence)
    keys = result.set_index(["unit_id", "member_id"]).index[::-1]
    incoming, digest = load_terrain_prior(second, first, keys)
    np.testing.assert_array_equal(incoming.next_weight, result.next_weight[::-1])
    _event(first, _evidence([.1, .2, .3, .4], None), overwrite=True)
    with pytest.raises(ValueError, match="changed during station selection"):
        _event(second, evidence, previous=first, selection_prior_sha256=digest)
