"""Stationary forcing errors for ensemble member trajectories."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

from openamundsen_da.core.random_walk import VARIABLES
from openamundsen_da.util.keyed_rng import keyed_rng


def pf_forcing_mode(da: Mapping) -> str | None:
    """Return the configured PF forcing evolution law, if any."""
    if "random_walk" in da:
        return "random_walk"
    if "forcing_persistence" in da:
        return "forcing_persistence"
    return None


def uses_evolving_forcing(da: Mapping) -> bool:
    """Whether the run applies forcing corrections at model time."""
    return pf_forcing_mode(da) is not None or da.get("method") == "particle_batch_smoother"


def validate_forcing_persistence(da: Mapping) -> tuple[float, ...]:
    """Resolve the shared settings, including the original smoother-only spelling."""
    if "random_walk" in da:
        raise ValueError("forcing_persistence is incompatible with random_walk")
    smoother = da.get("particle_batch_smoother", {})
    if not isinstance(smoother, Mapping):
        raise ValueError("particle_batch_smoother must be a mapping")
    if "forcing_persistence" in da and "forcing_persistence" in smoother:
        raise ValueError("Specify forcing_persistence once, under data_assimilation")
    block = da.get("forcing_persistence", smoother.get("forcing_persistence", {}))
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


# Retain the original parser name for callers using the PBS configuration.
validate_pbs_forcing = validate_forcing_persistence


class StationaryForcing:
    """Evolve offsets and log multipliers with the exact stationary Gaussian transition.

    The initial corrections come from prior_forcing. A member shares each
    innovation across terrain units. Each draw uses all four variable slots
    so changing one variable's persistence preserves the other three streams.
    """

    def __init__(self, da: Mapping, seed: int, member: str, origin, timestep, values, *, checkpoint=None):
        hours = np.asarray(validate_forcing_persistence(da))
        prior = da["prior_forcing"]
        self._active = np.isfinite(hours)
        self._multipliers = self._active & np.array([False, True, False, True])
        self._mean = np.array([0., float(prior["mu_p"]), 0., 0.])[self._active]
        sigma = np.array([float(prior[key]) for key in ("sigma_t", "sigma_p", "sigma_rh", "sigma_sw")])
        self._interval = pd.Timedelta(timestep)
        if pd.isna(self._interval) or self._interval <= pd.Timedelta(0):
            raise ValueError("The forcing timestep must be positive")
        elapsed = (self._interval / pd.Timedelta(hours=1)) / hours[self._active]
        self._rho = np.exp(-elapsed)
        self._noise = sigma[self._active] * np.sqrt(-np.expm1(-2 * elapsed))
        origin = pd.Timestamp(origin)
        self._time = origin if checkpoint is None else pd.Timestamp(checkpoint)
        elapsed = self._time - origin
        if pd.isna(elapsed) or elapsed < pd.Timedelta(0) or elapsed % self._interval:
            raise ValueError("Forcing checkpoint must lie on the model clock at or after initialization")
        # Keep the original PBS stream. Reconnect a child to its own innovations
        # at the absolute model tick, regardless of observation dates or ancestry.
        self._rng = keyed_rng(seed, "pbs_forcing", origin.isoformat(), member)
        ticks = elapsed // self._interval
        while ticks and self._active.any():
            chunk = min(ticks, 4096)
            self._rng.standard_normal((chunk, len(VARIABLES)))
            ticks -= chunk
        self._values = np.array(values, dtype=float, copy=True)
        if self._values.ndim != 2 or self._values.shape[1] != len(VARIABLES):
            raise ValueError("Expected one row of four forcing corrections per unit")
        self._validate_values()

    def _validate_values(self) -> None:
        if not np.isfinite(self._values).all() or (self._values[:, 1::2] <= 0).any():
            raise ValueError("Nonfinite forcing correction or nonpositive forcing multiplier")

    def at(self, timestamp) -> np.ndarray:
        """Advance to a model time using the same physical state as a checkpoint."""
        time = pd.Timestamp(timestamp)
        delta = time - self._time
        if pd.isna(delta) or delta < pd.Timedelta(0) or delta % self._interval:
            raise ValueError("Forcing times must advance on the model clock")
        if self._active.any():
            for _ in range(delta // self._interval):
                state = self._values.copy()
                state[:, self._multipliers] = np.log(state[:, self._multipliers])
                z = self._rng.standard_normal(len(VARIABLES))[self._active]
                departure = state[:, self._active] - self._mean
                state[:, self._active] = self._mean + self._rho * departure + self._noise * z
                state[:, self._multipliers] = np.exp(state[:, self._multipliers])
                self._values = state
            self._validate_values()
        self._time = time
        return self._values.copy()
