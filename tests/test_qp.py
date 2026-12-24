"""Check the sparse QP against analytic and condensed references."""

import numpy as np
import pytest
from scipy.optimize import minimize

from robotorchan_mpc.qp_probe import _validate, solve_qp


def test_active_bound_solution() -> None:
    x, u, cost = solve_qp()
    np.testing.assert_allclose(x, [[1], [0.5], [0.25]], atol=1e-7, rtol=0)
    np.testing.assert_allclose(u, [[-0.5], [-0.25]], atol=1e-7, rtol=0)
    assert cost == pytest.approx(5 / 16, abs=1e-7)


def test_condensed_slsqp_reference() -> None:
    # Eliminate all states and impose 0 <= 1 + cumsum(u) <= 1.
    reference = minimize(
        lambda u: 0.5 * (u @ u + np.sum((1 + u.cumsum()) ** 2)),
        x0=np.zeros(2),
        bounds=[(-0.5, 0.5)] * 2,
        constraints=[
            {"type": "ineq", "fun": lambda u: 1 + u.cumsum()},
            {"type": "ineq", "fun": lambda u: -u.cumsum()},
        ],
        method="SLSQP",
        options={"ftol": 1e-12},
    )
    assert reference.success, reference.message
    _, u, cost = solve_qp()
    np.testing.assert_allclose(u[:, 0], reference.x, atol=1e-7, rtol=0)
    assert cost == pytest.approx(reference.fun, abs=1e-7)


def test_infeasible_ceiling() -> None:
    with pytest.raises(RuntimeError, match="primal infeasible"):
        solve_qp(0.4)


@pytest.mark.parametrize("ceiling", [-1, np.nan, np.inf, np.ones(1)])
def test_invalid_ceiling(ceiling: float) -> None:
    with pytest.raises(ValueError):
        solve_qp(ceiling)


@pytest.mark.parametrize(
    ("candidate", "cost", "reason"),
    [
        ([0.5, 0.25], 0.0, "Invalid"),
        ([0.5, np.nan, -0.5, -0.25], 0.0, "Invalid"),
        ([0.5, 0.25, -0.5, -0.25], np.inf, "Invalid"),
        ([0.4, 0.2, -0.6, -0.2], 0.3, "bound"),
        ([1, 1.1, 0, 0.1], 1.11, "bound"),
        ([0.5, 0.2, -0.5, -0.25], 0.0, "dynamics"),
        ([0.5, 0.25, -0.5, -0.25], 0.0, "objective"),
    ],
)
def test_reject_bad_candidate(candidate: list[float], cost: float, reason: str) -> None:
    with pytest.raises(RuntimeError, match=reason):
        _validate(np.array(candidate), cost, 1.0)
