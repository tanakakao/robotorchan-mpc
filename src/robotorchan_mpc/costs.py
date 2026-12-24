"""Finite-horizon tracking cost in physical coordinates."""

from dataclasses import dataclass

import numpy as np

from ._validation import Array, check, scalar, snapshot


def input_changes(U: Array, previous: Array) -> Array:
    """Compute per-sample changes relative to the last actually applied input."""
    check("U", U, None, None)
    check("previous", previous, U.shape[1])
    with np.errstate(over="raise"):
        return np.diff(U, axis=0, prepend=previous[None, :])


def _weight(name: str, matrix: Array, size: int | None = None) -> Array:
    check(name, matrix, size, size)
    if not np.array_equal(matrix, matrix.T):
        raise ValueError(f"{name} must be square and symmetric")
    eigenvalues = np.linalg.eigvalsh(matrix)
    if not np.isfinite(eigenvalues).all():
        raise ValueError(f"nonfinite spectrum for {name}")
    # Rank-deficient Gram matrices can acquire roundoff-sized negative eigenvalues.
    tol = len(matrix) * np.finfo(float).eps * np.max(abs(eigenvalues))
    if name == "R" and eigenvalues[0] <= tol:
        raise ValueError("R must be numerically positive definite")
    if eigenvalues[0] < -tol or np.any(np.diag(matrix) < 0):
        raise ValueError(f"{name} must be positive semidefinite")
    return snapshot(matrix)


@dataclass(frozen=True, eq=False)
class QuadraticCost:
    """Stage state Q, input R, terminal state P and optional input-change S."""

    Q: Array
    R: Array
    P: Array
    S: Array | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "Q", _weight("Q", self.Q))
        object.__setattr__(self, "R", _weight("R", self.R))
        object.__setattr__(self, "P", _weight("P", self.P, len(self.Q)))
        if self.S is not None:
            object.__setattr__(self, "S", _weight("S", self.S, len(self.R)))

    def evaluate(self, X: Array, U: Array, *, x_ref: Array, u_ref: Array, previous: Array) -> float:
        """Sum unscaled quadratic forms, using P alone for the final state error."""
        check("U", U, None, self.R.shape[0])
        check("X", X, len(U) + 1, self.Q.shape[0])
        check("x_ref", x_ref, *X.shape)
        check("u_ref", u_ref, *U.shape)
        check("previous", previous, U.shape[1])
        with np.errstate(over="raise", invalid="raise"):
            x, u = X - x_ref, U - u_ref
            total = np.sum((x[:-1] @ self.Q) * x[:-1]) + np.sum((u @ self.R) * u)
            total += x[-1] @ self.P @ x[-1]
            if self.S is not None:
                delta = input_changes(U, previous)
                total += np.sum((delta @ self.S) * delta)
        return scalar("objective", total)
