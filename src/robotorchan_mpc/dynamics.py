"""Fixed-step dynamics and pure prediction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from ._validation import Array, check, scalar, snapshot


def _dimensions(A: Array, B: Array, dt: float, E: Array | None) -> None:
    check("A", A, None, None)
    nx = A.shape[0]
    if A.shape[1] != nx:
        raise ValueError("A must be square")
    check("B", B, nx, None)
    if E is not None:
        check("E", E, nx, None)
    if scalar("dt", dt) <= 0:
        raise ValueError("dt must be positive")


@dataclass(frozen=True, eq=False)
class LinearDynamics:
    """Discrete x_next = A x + B u + E w, sampled every dt seconds."""

    A: Array
    B: Array
    dt: float
    E: Array | None = None

    def __post_init__(self) -> None:
        _dimensions(self.A, self.B, self.dt, self.E)
        object.__setattr__(self, "A", snapshot(self.A))
        object.__setattr__(self, "B", snapshot(self.B))
        if self.E is not None:
            object.__setattr__(self, "E", snapshot(self.E))

    @classmethod
    def from_continuous(
        cls, A: Array, B: Array, dt: float, E: Array | None = None
    ) -> LinearDynamics:
        """Exact zero-order hold for both inputs, including singular continuous A."""
        _dimensions(A, B, dt, E)
        nx, nu = B.shape
        top = np.hstack((A, B) if E is None else (A, B, E))
        generator = np.zeros((top.shape[1], top.shape[1]))
        generator[:nx] = top
        blocks = expm(dt * generator)[:nx]
        return cls(
            blocks[:, :nx],
            blocks[:, nx : nx + nu],
            dt,
            None if E is None else blocks[:, nx + nu :],
        )

    @property
    def nx(self) -> int:
        return self.A.shape[0]

    @property
    def nu(self) -> int:
        return self.B.shape[1]

    def step(self, x: Array, u: Array, *, w: Array | None = None, t: float = 0.0) -> Array:
        """Predict a single state. Absolute time in seconds does not affect this LTI map."""
        check("x", x, self.nx)
        check("u", u, self.nu)
        scalar("t", t)
        if self.E is None and w is not None:
            raise ValueError("w requires a disturbance matrix E")
        with np.errstate(over="raise", invalid="raise"):
            result = self.A @ x + self.B @ u
            if self.E is not None:
                result += self.E @ check("w", w, self.E.shape[1])
        check("next state", result, self.nx)
        return result

    def check_disturbances(self, W: Array | None, horizon: int) -> None:
        """Require explicit predictions for every declared disturbance channel."""
        if self.E is not None:
            check("W", W, horizon, self.E.shape[1])
        elif W is not None:
            raise ValueError("W requires a disturbance matrix E")

    def rollout(self, x0: Array, U: Array, *, W: Array | None = None, t0: float = 0.0) -> Array:
        """Return X with the supplied initial state and one row per subsequent step."""
        return _rollout(self, x0, U, W, t0)


@dataclass(frozen=True, eq=False)
class NonlinearDynamics:
    """Differentiable discrete transition and its partials with respect to x and u."""

    nx: int
    nu: int
    dt: float
    transition: Callable[[Array, Array, Array | None, float, float], Array]
    jacobian: Callable[[Array, Array, Array | None, float, float], tuple[Array, Array]]
    nw: int = 0

    def __post_init__(self) -> None:
        if (
            any(type(n) is not int for n in (self.nx, self.nu, self.nw))
            or min(self.nx, self.nu) < 1
            or self.nw < 0
        ):
            raise ValueError("nx and nu must be positive integers and nw nonnegative")
        if scalar("dt", self.dt) <= 0:
            raise ValueError("dt must be positive")
        if not callable(self.transition) or not callable(self.jacobian):
            raise ValueError("transition and jacobian must be callable")

    def check_disturbances(self, W: Array | None, horizon: int) -> None:
        """Check declared exogenous inputs for the entire horizon."""
        if self.nw:
            check("W", W, horizon, self.nw)
        elif W is not None:
            raise ValueError("unexpected disturbances")

    def _arguments(
        self, x: Array, u: Array, w: Array | None, t: float
    ) -> tuple[Array, Array, Array | None, float, float]:
        if not self.nw and w is not None:
            raise ValueError("unexpected disturbance")
        return (
            snapshot(check("x", x, self.nx)),
            snapshot(check("u", u, self.nu)),
            snapshot(check("w", w, self.nw)) if self.nw else None,
            scalar("t", t),
            self.dt,
        )

    def step(self, x: Array, u: Array, *, w: Array | None = None, t: float = 0.0) -> Array:
        """Evaluate the frozen discrete map at time t in seconds."""
        value = self.transition(*self._arguments(x, u, w, t))
        return check("next state", value, self.nx).copy()

    def linearize(
        self, x: Array, u: Array, *, w: Array | None = None, t: float = 0.0
    ) -> tuple[Array, Array]:
        """Return discrete state and input Jacobians with forcing and time fixed."""
        a, b = self.jacobian(*self._arguments(x, u, w, t))
        return check("df/dx", a, self.nx, self.nx), check("df/du", b, self.nx, self.nu)

    def rollout(self, x0: Array, U: Array, *, W: Array | None = None, t0: float = 0.0) -> Array:
        """Predict the entire trajectory, including x0."""
        return _rollout(self, x0, U, W, t0)


def _rollout(
    model: LinearDynamics | NonlinearDynamics, x0: Array, U: Array, W: Array | None, t0: float
) -> Array:
    check("x0", x0, model.nx)
    check("U", U, None, model.nu)
    model.check_disturbances(W, len(U))
    start = scalar("t0", t0)
    X = np.empty((len(U) + 1, model.nx))
    X[0] = x0
    for k in range(len(U)):
        X[k + 1] = model.step(X[k], U[k], w=None if W is None else W[k], t=start + k * model.dt)
    return X
