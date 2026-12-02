"""Evolution of ensemble forcing corrections on a project-wide physical clock."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real

import numpy as np
import pandas as pd

from openamundsen_da.util.keyed_rng import keyed_rng, keyed_seed

# Matches the persisted correction order in core.terrain_forcing.PARAMETERS.
VARIABLES = ("air_temperature", "precipitation", "dew_point", "shortwave")
MULTIPLIERS = ("precipitation", "shortwave")


def regional_seed(seed: int, region_id: str | None) -> int:
    """Give independently runnable subdomains stable streams from one project seed."""
    if region_id is None:
        return seed
    if not isinstance(region_id, str) or not region_id.strip():
        raise ValueError("forcing_region_id must be a nonempty string")
    return keyed_seed(seed, "forcing_region", region_id)


@dataclass(frozen=True)
class WalkConfig:
    """Innovation interval, daily scales and multiplier centering in stored parameter order."""

    interval: pd.Timedelta
    std_24h: tuple[float, ...]
    mean_centered: tuple[bool, ...]

    @classmethod
    def parse(cls, block: Mapping, model_timestep: str | pd.Timedelta) -> WalkConfig:
        """Read the explicit per-variable innovation model from project YAML."""
        if not isinstance(block, Mapping) or set(block) != {"interval", *VARIABLES}:
            raise ValueError(f"random_walk requires interval and {', '.join(VARIABLES)}")
        value = block["interval"]
        if not isinstance(value, str) or not any(c.isalpha() or c == ":" for c in value):
            raise ValueError("random_walk.interval must be 'model' or a duration with units")
        try:
            interval = pd.Timedelta(model_timestep if value == "model" else value)
        except (ValueError, TypeError, OverflowError):
            # Also accept the fixed frequency aliases used by openAMUNDSEN, e.g. "h".
            from openamundsen_da.util.observation_time import parse_model_timestep

            try:
                interval = parse_model_timestep(model_timestep if value == "model" else value)
            except ValueError as exc:
                raise ValueError(f"Invalid random_walk.interval: {value!r}") from exc
        if pd.isna(interval) or interval <= pd.Timedelta(0):
            raise ValueError("random_walk.interval must be positive")

        strengths = []
        mean_centered = []
        for variable in VARIABLES:
            entry = block[variable]
            allowed = {"std_24h", "centering"} if variable in MULTIPLIERS else {"std_24h"}
            if not isinstance(entry, Mapping) or set(entry) - allowed:
                raise ValueError(f"Invalid random_walk.{variable} settings, expected {sorted(allowed)}")
            strength = entry.get("std_24h")
            if (isinstance(strength, bool) or not isinstance(strength, Real)
                    or not isfinite(strength) or strength < 0):
                raise ValueError(f"random_walk.{variable}.std_24h must be a finite nonnegative number")
            center = entry.get("centering")
            if variable in MULTIPLIERS and (strength or "centering" in entry) and center not in ("mean", "median"):
                raise ValueError(f"random_walk.{variable}.centering must be mean or median")
            strengths.append(float(strength))
            mean_centered.append(center == "mean")
        return cls(interval, tuple(strengths), tuple(mean_centered))


class ForcingWalk:
    """Advance unit corrections using one innovation per member, variable and clock tick."""

    def __init__(self, config: WalkConfig, seed: int, member: str, origin, checkpoint, values):
        self._origin = pd.Timestamp(origin)
        self._time = pd.Timestamp(checkpoint)
        self._interval = config.interval
        self._scale = np.asarray(config.std_24h) * sqrt(config.interval / pd.Timedelta(days=1))
        self._drift = np.where(config.mean_centered, -0.5 * self._scale**2, 0.0)
        self._member = member
        self._seed = seed
        self._values = np.array(values, dtype=float, copy=True)
        if self._time < self._origin or pd.isna(self._origin) or pd.isna(self._time):
            raise ValueError("Random walk checkpoint must be at or after project initialization")
        if self._values.ndim != 2 or self._values.shape[1] != len(VARIABLES):
            raise ValueError("Expected one row of four forcing corrections per unit")
        self._validate_values()

    def _validate_values(self) -> None:
        if not np.isfinite(self._values).all() or (self._values[:, 1::2] <= 0).any():
            raise ValueError("Nonfinite forcing correction or nonpositive forcing multiplier")

    def at(self, timestamp) -> np.ndarray:
        """Return corrections including all scheduled innovations through this model time."""
        time = pd.Timestamp(timestamp)
        if pd.isna(time) or time < self._time:
            raise ValueError("Random walk times must increase from the checkpoint")
        previous = (self._time - self._origin) // self._interval
        current = (time - self._origin) // self._interval
        for tick in range(previous + 1, current + 1):
            # Key by the absolute tick, independent of window boundaries and call order.
            draws = keyed_rng(self._seed, "forcing_walk", self._member, tick).standard_normal(len(VARIABLES))
            delta = self._scale * draws + self._drift
            self._values[:, ::2] += delta[::2]
            self._values[:, 1::2] *= np.exp(delta[1::2])
        self._time = time
        self._validate_values()
        return self._values.copy()
