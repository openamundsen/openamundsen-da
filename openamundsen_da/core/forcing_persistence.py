"""Stationary forcing errors for complete particle batch smoother trajectories."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

from openamundsen_da.core.random_walk import VARIABLES
from openamundsen_da.util.keyed_rng import keyed_rng


def validate_pbs_forcing(da: Mapping) -> tuple[float, ...]:
    """Return each variable's decorrelation time in hours (infinity for fixed)."""
    if "random_walk" in da:
        raise ValueError("particle_batch_smoother forcing_persistence is incompatible with random_walk")
    smoother = da.get("particle_batch_smoother", {})
    if not isinstance(smoother, Mapping):
        raise ValueError("particle_batch_smoother must be a mapping")
    block = smoother.get("forcing_persistence", {})
    if not isinstance(block, Mapping) or set(block) - set(VARIABLES):
        raise ValueError(f"forcing_persistence accepts only {', '.join(VARIABLES)}")
    hours = []
    for variable in VARIABLES:
        entry = block.get(variable, "fixed")
        if entry == "fixed":
            hours.append(float("inf"))
            continue
        if not isinstance(entry, Mapping) or set(entry) != {"decorrelation_hours"}:
            raise ValueError(f"forcing_persistence.{variable} must be 'fixed' or specify decorrelation_hours")
        duration = entry["decorrelation_hours"]
        if isinstance(duration, bool) or not isinstance(duration, Real) or not isfinite(duration) or duration <= 0:
            raise ValueError(f"forcing_persistence.{variable}.decorrelation_hours must be finite and positive")
        hours.append(float(duration))
    return tuple(hours)


class StationaryForcing:
    """Evolve offsets and log multipliers with the exact stationary Gaussian transition.

    The initial corrections come from prior_forcing. A member shares each
    innovation across terrain units. Each draw uses all four variable slots
    so changing one variable's persistence preserves the other three streams.
    """

    def __init__(self, da: Mapping, seed: int, member: str, origin, timestep, values):
        hours = np.asarray(validate_pbs_forcing(da))
        prior = da["prior_forcing"]
        self._active = np.isfinite(hours)
        self._multipliers = self._active & np.array([False, True, False, True])
        self._mean = np.array([0., float(prior["mu_p"]), 0., 0.])[self._active]
        sigma = np.array([float(prior[key]) for key in ("sigma_t", "sigma_p", "sigma_rh", "sigma_sw")])
        self._interval = pd.Timedelta(timestep)
        elapsed = (self._interval / pd.Timedelta(hours=1)) / hours[self._active]
        self._rho = np.exp(-elapsed)
        self._noise = sigma[self._active] * np.sqrt(-np.expm1(-2 * elapsed))
        self._time = pd.Timestamp(origin)
        self._rng = keyed_rng(seed, "pbs_forcing", self._time.isoformat(), member)
        self._values = np.array(values, dtype=float, copy=True)
        self._latent = self._values.copy()
        self._latent[:, self._multipliers] = np.log(self._values[:, self._multipliers])

    def at(self, timestamp) -> np.ndarray:
        """Return corrections at a model time, advancing any intervening ticks."""
        time = pd.Timestamp(timestamp)
        delta = time - self._time
        if pd.isna(delta) or delta < pd.Timedelta(0) or delta % self._interval:
            raise ValueError("Forcing times must advance on the smoothing window's model clock")
        if delta and self._active.any():
            state = self._latent[:, self._active]
            for _ in range(delta // self._interval):
                z = self._rng.standard_normal(len(VARIABLES))[self._active]
                state = self._mean + self._rho * (state - self._mean) + self._noise * z
            self._latent[:, self._active] = state
            self._values[:, self._active] = state
            self._values[:, self._multipliers] = np.exp(self._latent[:, self._multipliers])
            if not np.isfinite(self._values).all() or (self._values[:, self._multipliers] <= 0).any():
                raise ValueError("Nonfinite forcing correction or nonpositive forcing multiplier")
        self._time = time
        return self._values.copy()
