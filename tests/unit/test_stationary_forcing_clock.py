"""Stationary forcing on a continuous model clock and across PF restarts."""

import numpy as np
import pandas as pd
import pytest

from openamundsen_da.core.forcing_persistence import StationaryForcing


ORIGIN = pd.Timestamp("2022-10-01")
PRIOR = dict(sigma_t=0.5, sigma_rh=0.3, mu_p=0.1, sigma_p=0.4, sigma_sw=0.12)
PERSISTENCE = {name: {"decorrelation_hours": hours} for name, hours in
               [("air_temperature", 5), ("precipitation", 71), ("shortwave", 12)]}
VALUES = [[0.35, 0.62, -0.75, 0.92], [-0.5, 1.33, 0.2, 1.27]]


def trajectory(member="member_001", values=VALUES, checkpoint=None, **options):
    da = {"prior_forcing": PRIOR, **(options or {"forcing_persistence": PERSISTENCE})}
    return StationaryForcing(da, 17, member, ORIGIN, "3h", values, checkpoint=checkpoint)


@pytest.mark.parametrize("cut", [1, 13, 4097])
def test_uninterrupted_reference_matches_pf_split_at_arbitrary_window(cut):
    boundary = ORIGIN + pd.Timedelta(hours=3 * cut)
    end = boundary + pd.Timedelta(hours=6)
    continuous = trajectory()
    checkpoint = continuous.at(boundary)
    restarted = trajectory(values=checkpoint, checkpoint=boundary)
    np.testing.assert_array_equal(restarted.at(boundary), checkpoint)
    np.testing.assert_array_equal(restarted.at(end), continuous.at(end))
    np.testing.assert_array_equal(continuous.at(end), trajectory().at(end))


def test_child_inherits_parent_per_unit_then_uses_its_own_innovations():
    boundary = ORIGIN + pd.Timedelta(hours=12)
    parent_a = trajectory().at(boundary)
    parent_b = trajectory("member_002").at(boundary)
    inherited = np.stack([parent_a[0], parent_b[1]])
    next_time = boundary + pd.Timedelta(hours=3)
    children = [trajectory(member, inherited, checkpoint=boundary) for member in ("child_a", "child_b")]
    for child in children:
        np.testing.assert_array_equal(child.at(boundary), inherited)
    first, second = [child.at(next_time) for child in children]
    assert np.all(first[:, 0] != second[:, 0])
    np.testing.assert_array_equal(first[:, 2], inherited[:, 2])
    # Both terrain units use the same member's temperature innovation.
    assert first[0, 0] - first[1, 0] == pytest.approx((inherited[0, 0] - inherited[1, 0]) * np.exp(-3 / 5))


def test_filter_and_smoother_share_seeded_forcing_for_one_window():
    end = ORIGIN + pd.Timedelta(hours=60)
    old = trajectory(method="particle_batch_smoother", particle_batch_smoother={"forcing_persistence": PERSISTENCE})
    shared = trajectory(method="particle_batch_smoother", forcing_persistence=PERSISTENCE)
    # Seeded PBS output before stationary propagation was shared with the PF.
    expected = [[-0.5258632202657256, 0.8756019866092124, -0.75, 1.0823925124661424],
                [-0.525868442846226, 1.2152839795616541, 0.2, 1.0847463538291682]]
    np.testing.assert_allclose(old.at(end), expected, rtol=1e-14, atol=1e-15)
    np.testing.assert_array_equal(old.at(end), shared.at(end))
    np.testing.assert_array_equal(shared.at(end), trajectory().at(end))
