"""Two-step scalar integrator reference, in dimensionless units."""

import numpy as np
import osqp
from numpy.typing import NDArray
from scipy import sparse

_TOL = 1e-7


def _validate(z: NDArray[np.float64], objective: float, ceiling: float) -> None:
    """Reconstruct dynamics and cost independently of the sparse solver matrices."""
    if z.shape != (4,) or not np.isfinite(z).all() or not np.isfinite(objective):
        raise RuntimeError("Invalid QP candidate")
    x, u = z[:2], z[2:]
    if (x < -_TOL).any() or (x > ceiling + _TOL).any() or (abs(u) > 0.5 + _TOL).any():
        raise RuntimeError("QP bound violation")
    if np.max(abs(np.diff(np.r_[1.0, x]) - u)) > _TOL:
        raise RuntimeError("QP dynamics violation")
    if abs(0.5 * (x @ x + u @ u) - objective) > _TOL:
        raise RuntimeError("Inconsistent QP objective")


def solve_qp(
    ceiling: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Return checked X (3,1), U (2,1) and cost. Only future states have a ceiling.

    Raise ValueError for invalid bounds and RuntimeError for an unsuccessful solve
    or a rejected candidate. No fallback or control action is produced.
    """
    if not np.isscalar(ceiling) or not np.isfinite(ceiling) or ceiling < 0:
        raise ValueError("Expected a finite nonnegative state ceiling")

    # z = (x1, x2, u0, u1). x0 = 1 is eliminated.
    dynamics = [[1, 0, -1, 0], [-1, 1, 0, -1]]
    identity = sparse.eye(4, format="csc")
    solver = osqp.OSQP()
    solver.setup(
        P=identity,
        q=np.zeros(4),
        A=sparse.vstack([sparse.csc_matrix(dynamics), identity], format="csc"),
        l=np.array([1.0, 0, 0, 0, -0.5, -0.5]),
        u=np.array([1.0, 0, ceiling, ceiling, 0.5, 0.5]),
        eps_abs=1e-9,
        eps_rel=1e-9,
        verbose=False,
    )
    result = solver.solve(raise_error=False)
    if result.info.status != "solved" or result.x is None:
        raise RuntimeError(f"QP rejected: {result.info.status}")
    _validate(result.x, result.info.obj_val, ceiling)
    return np.r_[1.0, result.x[:2]][:, None], result.x[2:, None], result.info.obj_val


if __name__ == "__main__":
    states, inputs, cost = solve_qp()
    print(f"X={states.ravel()}, U={inputs.ravel()}, J={cost:.9f}")
