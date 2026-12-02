"""Scientific contract for the stochastic forcing clock."""

import numpy as np
import pandas as pd
import pytest

from openamundsen_da.core.random_walk import ForcingWalk, WalkConfig, regional_seed

START = pd.Timestamp("2023-04-26")
VALUES = [[1., 1., 2., 1.], [2., .5, 0., 2.]]


def config(interval="3h", center="mean"):
    return WalkConfig.parse({
        "interval": interval,
        "air_temperature": {"std_24h": 1.},
        "precipitation": {"std_24h": 0.3, "centering": center},
        "dew_point": {"std_24h": 0.},
        "shortwave": {"std_24h": 0.3, "centering": center},
    }, "3h")


@pytest.mark.parametrize("interval", ["1h", "model", "5h", "12h"])
def test_restart_matches_unbroken_clock(interval):
    cfg = config(interval)
    times = pd.date_range(START, periods=10, freq="3h")
    walk = ForcingWalk(cfg, 7, "member_001", START, START, VALUES)
    assert np.array_equal(walk.at(times[0]), VALUES)
    for t in times[1:8]:
        parent = walk.at(t)
    child = ForcingWalk(cfg, 7, "member_001", START, times[7], parent)
    for t in times[8:]:
        assert np.array_equal(child.at(t), walk.at(t))
        assert np.array_equal(child.at(t), walk.at(t))


def test_siblings_diverge_only_after_first_scheduled_tick():
    cfg = config("6h")
    checkpoint = START + pd.Timedelta("06h")
    parent = ForcingWalk(cfg, 2, "parent", START, START, VALUES).at(checkpoint)
    children = [ForcingWalk(cfg, 2, name, START, checkpoint, parent) for name in ("a", "b")]
    for walk in children:
        np.testing.assert_array_equal(walk.at(checkpoint + pd.Timedelta("3h")), parent)
    a, b = [walk.at(checkpoint + pd.Timedelta("6h")) for walk in children]
    assert a[0, 0] != b[0, 0]
    for values in (a, b):
        np.testing.assert_allclose(values[1, 0] - values[0, 0], 1.)
        np.testing.assert_array_equal(values[:, 2], parent[:, 2])
        np.testing.assert_allclose(values[0, 1::2] / values[1, 1::2], [2., .5])


def test_centering_and_elapsed_time_dispersion():
    end = START + pd.Timedelta(days=5)
    results = []
    for center in ("mean", "median"):
        cfg = config("24h", center)
        results.append(np.array([ForcingWalk(cfg, seed, "a", START, START, VALUES).at(end)[0]
                                 for seed in range(1200)]))
    arithmetic, log_centered = results
    np.testing.assert_allclose(np.log(log_centered[:, 1] / arithmetic[:, 1]), 5 * .3**2 / 2)
    assert arithmetic[:, 1].mean() == pytest.approx(1, abs=.08)
    assert np.median(log_centered[:, 1]) == pytest.approx(1, abs=.08)
    assert arithmetic[:, 0].std() == pytest.approx(np.sqrt(5), rel=.08)


def test_regional_stream_identity():
    assert regional_seed(11, None) == 11
    assert regional_seed(11, "west") == regional_seed(11, "west")
    assert regional_seed(11, "west") != regional_seed(11, "east")


@pytest.mark.parametrize("value", ["3", "0h", "-1h", "", "model_step", "NaT"])
def test_invalid_clock_rejected(value):
    with pytest.raises(ValueError, match="interval"):
        config(value)


def test_duration_can_use_model_frequency_spelling():
    assert config("h").interval == pd.Timedelta(hours=1)
