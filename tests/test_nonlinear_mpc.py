"""A nonlinear thermal benchmark and independent trajectory checks."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize

from robotorchan_mpc import Box, HorizonProblem, NonlinearDynamics, QuadraticCost, SolveStatus
from robotorchan_mpc.nonlinear_mpc import NonlinearMPC, _evaluate


def thermal() -> HorizonProblem:
    """Normalized excess temperature, nonlinear heat loss and known thermal load."""
    model = NonlinearDynamics(
        nx=1,
        nu=1,
        nw=1,
        dt=0.25,
        transition=lambda x, u, w, t, dt: x + dt * (u - 0.3 * x**3 + w + 0.01 * t),
        jacobian=lambda x, u, w, t, dt: (np.diag(1 - 0.9 * dt * x**2), np.eye(1) * dt),
    )
    one = np.eye(1)
    return HorizonProblem(
        model=model,
        model_version="heat",
        t0=2.0,
        W=np.array([[0.1], [0.0], [-0.1], [0.1]]),
        x0=np.array([0.3]),
        x_ref=np.ones((5, 1)),
        u_ref=np.full((4, 1), 0.1),
        previous=np.zeros(1),
        cost=QuadraticCost(one, 0.05 * one, 3 * one, 0.1 * one),
        state_bounds=Box(np.zeros(1), np.array([0.85])),
        input_bounds=Box(np.zeros(1), np.ones(1)),
        change_bounds=Box(np.array([-0.4]), np.array([0.4])),
        soft_state_bounds=Box(np.array([0.4]), np.array([0.75])),
        slack_weights=np.array([0.5]),
    )


def test_direct_transcription() -> None:
    # Independent NLP with four future temperatures and four controls.
    def defects(z: np.ndarray) -> np.ndarray:
        old = np.r_[0.3, z[:3]]
        return (
            z[:4] - old - 0.25 * (z[4:] - 0.3 * old**3 + np.array([0.12, 0.0225, -0.075, 0.1275]))
        )

    def objective(z: np.ndarray) -> float:
        x = np.r_[0.3, z[:4]]
        u = z[4:]
        return (
            np.sum((x[:-1] - 1) ** 2)
            + 3 * (x[-1] - 1) ** 2
            + 0.05 * np.sum((u - 0.1) ** 2)
            + 0.1 * np.sum(np.diff(np.r_[0, u]) ** 2)
            + 0.5 * np.sum(np.maximum(0.4 - x, 0) ** 2 + np.maximum(x - 0.75, 0) ** 2)
        )

    ref = minimize(
        objective,
        np.full(8, 0.3),
        method="SLSQP",
        bounds=[(0, 0.85)] * 4 + [(0, 1)] * 4,
        constraints=[
            {"type": "eq", "fun": defects},
            {"type": "ineq", "fun": lambda z: 0.4 - abs(np.diff(np.r_[0, z[4:]]))},
        ],
        options={"ftol": 1e-12},
    )
    assert ref.success, ref.message
    plan = NonlinearMPC().solve(thermal())
    assert plan.feasible and plan.action is not None
    candidate = np.r_[plan.X[1:, 0], plan.U[:, 0]]
    np.testing.assert_allclose(candidate, ref.x, rtol=0, atol=2e-5)
    np.testing.assert_allclose(defects(candidate), 0, rtol=0, atol=1e-12)
    assert plan.objective == pytest.approx(ref.fun, abs=1e-8)
    assert plan.action[0] == pytest.approx(0.4, abs=1e-7)
    assert plan.state_residual.max() <= 1e-7
    assert plan.change_residual.max() <= 1e-7
    assert plan.slack_cost > 0


def test_centered_differences() -> None:
    p = thermal()
    z = np.array([0.3, 0.7, 0.85, 0.6])
    _, gradient, margins, jac = _evaluate(p, z)
    assert margins.shape == (16,)
    for i, direction in enumerate(np.eye(4)):
        h = 1e-6
        plus = _evaluate(p, z + h * direction)
        minus = _evaluate(p, z - h * direction)
        assert gradient[i] == pytest.approx((plus[0] - minus[0]) / (2 * h), abs=1e-8)
        np.testing.assert_allclose(jac[:, i], (plus[2] - minus[2]) / (2 * h), rtol=0, atol=1e-8)


def test_coupled_nonlinear_control_gradient() -> None:
    p = thermal()
    model = NonlinearDynamics(
        2,
        2,
        0.5,
        lambda x, u, w, t, dt: np.array([x[0] + dt * x[1], x[1] + u[0] ** 2 + np.sin(u[1])]),
        lambda x, u, w, t, dt: (
            np.array([[1.0, dt], [0.0, 1.0]]),
            np.array([[0.0, 0.0], [2 * u[0], np.cos(u[1])]]),
        ),
    )
    bound = Box(-np.ones(2), np.ones(2))
    p = replace(
        p,
        model=model,
        W=None,
        x0=np.zeros(2),
        previous=np.ones(2),
        state_bounds=bound,
        input_bounds=bound,
        soft_state_bounds=None,
        slack_weights=None,
        x_ref=np.ones((3, 2)),
        u_ref=np.zeros((2, 2)),
        change_bounds=None,
        cost=QuadraticCost(np.eye(2), np.eye(2), np.eye(2)),
    )
    z = np.array([0.1, 0.2, 0.3, -0.4])
    _, gradient, _, jac = _evaluate(p, z)
    for i, d in enumerate(np.eye(4) * 1e-6):
        a, b = _evaluate(p, z + d), _evaluate(p, z - d)
        np.testing.assert_allclose(
            np.r_[gradient[i], jac[:, i]], np.r_[a[0] - b[0], a[2] - b[2]] / 2e-6, atol=1e-8, rtol=0
        )


def test_rejections() -> None:
    p = thermal()
    bad = replace(p.model, jacobian=lambda *args: (np.eye(2), np.eye(1)))
    for controller, problem, status in [
        (NonlinearMPC(), replace(p, x0=np.ones(1)), SolveStatus.INFEASIBLE),
        (NonlinearMPC(), replace(p, model=bad), SolveStatus.NUMERICAL_FAILURE),
        (NonlinearMPC(deadline_seconds=1e-12), p, SolveStatus.TIMEOUT),
        (NonlinearMPC(max_iter=1), p, SolveStatus.UNKNOWN),
    ]:
        result = controller.solve(problem)
        assert result.status is status and result.action is None
    with pytest.raises(ValueError):
        NonlinearMPC().solve(p, initial_inputs=np.ones(4))
    with pytest.raises(ValueError):
        replace(p, W=None)
    with pytest.raises(ValueError):
        p.model.step(p.x0, p.previous, w=np.zeros(2))


def test_incompatible_rate_limit_and_nonfinite_model() -> None:
    p = thermal()
    impossible = replace(p, previous=np.array([2.0]))
    plan = NonlinearMPC().solve(impossible)
    assert plan.action is None and plan.status is SolveStatus.UNKNOWN
    broken = replace(p.model, transition=lambda *args: np.array([np.nan]))
    plan = NonlinearMPC().solve(replace(p, model=broken))
    assert plan.action is None and plan.status is SolveStatus.NUMERICAL_FAILURE


def test_single_step_nonlinear_analytic_optimum() -> None:
    # x1=u^2. (x1-1)^2 + u^2/2 has its unique minimum on [0,1] at sqrt(3/4).
    one = np.eye(1)
    model = NonlinearDynamics(
        1,
        1,
        1.0,
        lambda x, u, w, t, dt: u**2,
        lambda x, u, w, t, dt: (np.zeros((1, 1)), np.diag(2 * u)),
    )
    box = Box(np.zeros(1), np.ones(1))
    p = HorizonProblem(
        model=model,
        model_version="square",
        cost=QuadraticCost(one, 0.5 * one, one),
        x0=np.zeros(1),
        previous=np.zeros(1),
        state_bounds=box,
        input_bounds=box,
        x_ref=np.array([[0.0], [1.0]]),
        u_ref=np.zeros((1, 1)),
    )
    result = NonlinearMPC().solve(p, initial_inputs=np.array([[0.6]]))
    np.testing.assert_allclose(result.action, [np.sqrt(0.75)], atol=1e-5, rtol=0)
    assert result.objective == pytest.approx(0.4375, abs=1e-9)
