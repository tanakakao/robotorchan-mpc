"""Causal replay of partially observed linear systems with the optional upstream EKF."""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from robotorchan.physics import extended_kalman_filter
from torch import Tensor

from ._validation import Array, check, snapshot
from .dynamics import LinearDynamics


def _covariance(name: str, value: Array, size: int, *, positive: bool = False) -> Array:
    check(name, value, size, size)
    tolerance = 100 * np.finfo(float).eps * np.max(np.abs(value))
    if not np.allclose(value, value.T, rtol=0, atol=tolerance):
        raise ValueError(f"{name} must be symmetric")
    symmetric = value * 0.5 + value.T * 0.5
    minimum = np.linalg.eigvalsh(symmetric)[0]
    if positive and minimum <= 0:
        raise ValueError(f"{name} must be positive definite")
    if minimum < -tolerance:
        raise ValueError(f"{name} must be positive semidefinite")
    return symmetric


@dataclass(frozen=True, eq=False)
class GaussianBelief:
    """Immutable state moments in physical coordinates at a single sample."""

    mean: Array
    covariance: Array

    def __post_init__(self) -> None:
        check("mean", self.mean, None)
        covariance = _covariance("covariance", self.covariance, len(self.mean))
        object.__setattr__(self, "mean", snapshot(self.mean))
        object.__setattr__(self, "covariance", snapshot(covariance))


def estimate_state(
    model: LinearDynamics,
    prior: GaussianBelief,
    applied: Array,
    observations: Array,
    *,
    H: Array,
    process_covariance: Array,
    measurement_covariance: Array,
    arrivals: NDArray[np.int64] | None = None,
    W: Array | None = None,
) -> GaussianBelief:
    """Filter through step k=len(applied) from the pre-measurement prior at step zero.

    Rows identify acquisition steps. Each component arrives at its int64 step
    (default immediate), or is missing (NaN). Replay uses only rows 0..k and
    components available by k. Supply exactly k applied inputs and, for models
    with E, k known disturbance rows. All physical arrays are CPU NumPy float64.
    """
    check("prior mean", prior.mean, model.nx)
    check("H", H, None, model.nx)
    ny = len(H)
    Q = _covariance("process_covariance", process_covariance, model.nx)
    R = _covariance("measurement_covariance", measurement_covariance, ny, positive=True)
    if type(applied) is not np.ndarray or applied.ndim != 2:
        raise ValueError("applied must be a matrix")
    k = len(applied)
    check("applied", applied, k, model.nu)
    model.check_disturbances(W, k)
    if (
        type(observations) is not np.ndarray
        or observations.dtype != np.float64
        or observations.ndim != 2
        or observations.shape[1] != ny
        or len(observations) <= k
    ):
        raise ValueError("observations must be float64 with at least k+1 rows and ny columns")
    available = observations[: k + 1].copy()
    if arrivals is not None:
        if (
            type(arrivals) is not np.ndarray
            or arrivals.dtype != np.int64
            or arrivals.shape != observations.shape
        ):
            raise ValueError("arrivals must be int64 and match observations")
        steps = arrivals[: k + 1]
        if np.any(steps < np.arange(k + 1)[:, None]):
            raise ValueError("arrivals cannot precede acquisition")
        available[steps > k] = np.nan
    if np.isinf(available).any():
        raise ValueError("available observations cannot be infinite")

    # Index in sample steps. A, B, E and Q are already discrete at model.dt.
    offsets = applied @ model.B.T
    if W is not None and model.E is not None:
        offsets += W @ model.E.T
    A, C, inputs, noise = (torch.from_numpy(a.copy()) for a in (model.A, H, offsets, Q))

    def transition(x: Tensor, previous: Tensor, current: Tensor) -> Tensor:
        return A @ x + inputs[int(previous.item())]

    result = extended_kalman_filter(
        torch.arange(k + 1, dtype=torch.float64, device="cpu"),
        torch.from_numpy(available),
        torch.from_numpy(prior.mean.copy()),
        torch.from_numpy(prior.covariance.copy()),
        transition=transition,
        observation=lambda x, time: C @ x,
        process_covariance=lambda x, previous, current: noise,
        observation_covariance=torch.from_numpy(R),
    )
    return GaussianBelief(result.filtered_mean[-1].numpy(), result.filtered_covariance[-1].numpy())
