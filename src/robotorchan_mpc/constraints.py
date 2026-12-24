"""Hard componentwise bounds in physical units."""

from dataclasses import dataclass

import numpy as np

from ._validation import Array, check, snapshot


@dataclass(frozen=True, eq=False)
class Box:
    """Finite bounds shared by all rows of one trajectory."""

    lower: Array
    upper: Array

    def __post_init__(self) -> None:
        check("lower", self.lower, None)
        check("upper", self.upper, *self.lower.shape)
        if (self.lower > self.upper).any():
            raise ValueError("lower bound exceeds upper bound")
        object.__setattr__(self, "lower", snapshot(self.lower))
        object.__setattr__(self, "upper", snapshot(self.upper))

    def residual(self, values: Array) -> Array:
        """Return max(lower - values, values - upper). Positive means violation."""
        check("values", values, None, len(self.lower))
        with np.errstate(over="raise"):
            return np.maximum(self.lower - values, values - self.upper)
