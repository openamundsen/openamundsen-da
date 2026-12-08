"""Retained fields preserve exact forecast probabilities and scene identity."""

import numpy as np
import pandas as pd
import pytest

from openamundsen_da.benchmark.optical_scores import OpticalUpdateFields
from openamundsen_da.benchmark.optical_support import read_optical_update, write_optical_update


def test_optical_support_round_trip_validates_provenance_and_has_stable_bytes(tmp_path):
    date = pd.Timestamp("2023-05-01")
    evidence = dict(
        source="tileA.tif;tileB.tif", observation_time="2023-05-01T10:01:04+00:00",
        matched_model_time="2023-05-01T10:00:00", model_h0=0.1, weight_sha256="784a" * 16,
    )
    fields = OpticalUpdateFields(
        **evidence, control=np.array([[0, 1, np.nan]]),
        prior=np.array([[0.10, 0.95, np.nan]]), posterior=np.array([[0.01, 1.0, np.nan]]),
    )
    assert read_optical_update(tmp_path, event_time=date, **evidence) is None
    path = write_optical_update(tmp_path, event_time=date, fields=fields)
    first = path.read_bytes()
    write_optical_update(tmp_path, event_time=date, fields=fields)
    assert path.read_bytes() == first
    restored = read_optical_update(tmp_path, event_time=date, **evidence)
    for name in ("control", "prior", "posterior"):
        np.testing.assert_array_equal(getattr(restored, name), getattr(fields, name))
    for key in evidence:
        mismatched = {**evidence, key: 0.15 if key == "model_h0" else "different"}
        with pytest.raises(ValueError, match=key):
            read_optical_update(tmp_path, event_time=date, **mismatched)
