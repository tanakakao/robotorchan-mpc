"""Independent numerical checks for the sparse linear MPC controller."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize

from robotorchan_mpc import (
    Box,
    HorizonProblem,
    LinearDynamics,
    LinearPlant,
    QuadraticCost,
    SolveStatus,
)
from robotorchan_mpc.linear_mpc import LinearMPC, _shift


def box(limit: float, n: int = 1) -> Box:
    return Box(-limit * np.ones(n), limit * np.ones(n))


def integrator(n: int = 3) -> HorizonProblem:
    one = np.eye(1)
    return HorizonProblem(
        model=LinearDynamics(one, one, 1.0),
        model_version="unit",
        x0=np.ones(1),
        previous=np.zeros(1),
        x_ref=np.zeros((n + 1, 1)),
        u_ref=np.zeros((n, 1)),
        cost=QuadraticCost(one, one, one),
        state_bounds=box(10),
        input_bounds=box(10),
    )


def test_finite_horizon_riccati() -> None:
    m = LinearDynamics(np.array([[1.0, 0.2], [0.0, 1.0]]), np.array([[0.02], [0.2]]), 0.2)
    cost = QuadraticCost(np.diag([2.0, 1.0]), 0.2 * np.eye(1), np.diag([8.0, 3.0]))
    p = replace(
        integrator(12),
        model=m,
        x0=np.array([1.0, -0.2]),
        cost=cost,
        x_ref=np.zeros((13, 2)),
        state_bounds=box(100, 2),
        input_bounds=box(100),
    )
    P = cost.P
    gains = []
    for _ in range(12):
        K = np.linalg.solve(cost.R + m.B.T @ P @ m.B, m.B.T @ P @ m.A)
        gains.append(K)
        P = cost.Q + m.A.T @ P @ (m.A - m.B @ K)
    x = p.x0
    inputs = []
    for K in reversed(gains):
        inputs.append(-K @ x)
        x = m.A @ x + m.B @ inputs[-1]
    plan = LinearMPC().solve(p)
    assert plan.feasible and plan.status is SolveStatus.OPTIMAL
    np.testing.assert_allclose(plan.U, inputs, rtol=0, atol=1e-6)
    assert plan.objective == pytest.approx(p.x0 @ P @ p.x0, abs=1e-6)


def test_independent_condensed_tracking_reference() -> None:
    one = np.eye(1)
    p = replace(
        integrator(),
        model=LinearDynamics(one, one, 1.0, one),
        W=np.array([[0.1], [-0.2], [0.1]]),
        x_ref=np.array([[0.5], [0.4], [0.1], [0.0]]),
        u_ref=np.array([[0.2], [0.1], [-0.1]]),
        previous=np.array([0.1]),
        cost=QuadraticCost(one, 0.3 * one, 4 * one, 0.5 * one),
        input_bounds=box(0.35),
        change_bounds=box(0.3),
        state_bounds=Box(np.array([0.1]), np.array([2.0])),
    )

    def states(u: np.ndarray) -> np.ndarray:
        return 1 + np.cumsum(u + np.array([0.1, -0.2, 0.1]))

    def objective(u: np.ndarray) -> float:
        x, y, z = states(u)
        return (
            0.25
            + (x - 0.4) ** 2
            + (y - 0.1) ** 2
            + 4 * z**2
            + 0.3 * np.sum((u - [0.2, 0.1, -0.1]) ** 2)
            + 0.5 * np.sum(np.diff(np.r_[0.1, u]) ** 2)
        )

    ref = minimize(
        objective,
        np.zeros(3),
        bounds=[(-0.35, 0.35)] * 3,
        method="SLSQP",
        constraints={
            "type": "ineq",
            "fun": lambda u: np.r_[
                states(u) - 0.1, 2 - states(u), 0.3 - abs(np.diff(np.r_[0.1, u]))
            ],
        },
        options={"ftol": 1e-12},
    )
    assert ref.success
    result = LinearMPC().solve(p)
    assert result.feasible
    np.testing.assert_allclose(result.U[:, 0], ref.x, atol=1e-6, rtol=0)
    assert result.objective == pytest.approx(ref.fun, abs=1e-6)
    assert result.U[0, 0] == pytest.approx(-0.2, abs=1e-6)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_soft_box_does_not_relax_hard_bounds(sign: float) -> None:
    p = replace(
        integrator(1),
        x0=np.zeros(1),
        x_ref=np.array([[0.0], [4.0 * sign]]),
        soft_state_bounds=box(0.5),
        slack_weights=np.array([2.0]),
    )
    result = LinearMPC().solve(p)
    # min (u-4)^2 + u^2 + 2(u-0.5)^2 on the active positive branch.
    assert result.feasible
    np.testing.assert_allclose(result.action, [1.25 * sign], atol=1e-7)
    np.testing.assert_allclose(result.slack, [[0], [0.75]], atol=1e-7)
    assert result.slack_cost == pytest.approx(1.125)
    assert result.objective == pytest.approx(10.25)
    assert replace(result, slack=np.zeros((2, 1))).action is None
    assert replace(result, slack=np.array([[-1.0], [0.75]])).action is None
    hard = LinearMPC().solve(replace(p, state_bounds=box(1)))
    np.testing.assert_allclose(hard.action, [sign], atol=1e-7)
    impossible = LinearMPC().solve(replace(p, state_bounds=box(1), x0=np.array([2.0])))
    assert impossible.status is SolveStatus.INFEASIBLE and impossible.action is None


def test_warm_shift_and_closed_loop() -> None:
    p = replace(integrator(6), input_bounds=box(0.4), change_bounds=box(0.25))
    plant = LinearPlant(p.model, p.x0)
    controller = LinearMPC()
    last = None
    for _ in range(12):
        cold = controller.solve(p)
        plan = controller.solve(p, warm_start=last)
        assert plan.feasible and plan.action is not None
        np.testing.assert_allclose(plan.U, cold.U, atol=1e-6, rtol=0)
        if last is not None:
            guess = _shift(p, last)
            np.testing.assert_array_equal(guess[-6:], last.U[[1, 2, 3, 4, 5, 5], 0])
            assert guess[0] == p.x0[0]
        plant.step(plan.action)
        p = replace(p, x0=plant.state, previous=plan.action, t0=plant.time)
        last = plan
    assert abs(plant.state[0]) < 1e-3  # Zero input baseline stays at 1.
    with pytest.raises(ValueError):
        controller.solve(replace(p, model_version="changed"), warm_start=last)


def test_failure_paths() -> None:
    p = integrator()
    for controller, status in [
        (LinearMPC(max_iter=1), SolveStatus.UNKNOWN),
        (LinearMPC(deadline_seconds=1e-12), SolveStatus.TIMEOUT),
    ]:
        plan = controller.solve(p)
        assert plan.status is status and plan.action is None
        assert plan.solve_seconds > 0
    with pytest.raises(ValueError):
        replace(p, soft_state_bounds=box(0.5), slack_weights=np.zeros(1))
    with pytest.raises(ValueError):
        replace(p, soft_state_bounds=box(11), slack_weights=np.ones(1))


def test_coupled_inputs_one_step() -> None:
    # At x0=0, solve the unconstrained normal equations including previous input.
    B = np.array([[1.0, 0.2], [-0.5, 1.0]])
    P = np.array([[2.0, 0.1], [0.1, 1.0]])
    R = np.array([[1.0, 0.5], [0.5, 2.0]])
    S = np.array([[2.0, -0.2], [-0.2, 3.0]])
    target = np.array([0.5, 1.0])
    bias = np.array([0.1, -0.2])
    previous = np.array([0.2, 0.3])
    problem = HorizonProblem(
        model=LinearDynamics(np.eye(2), B, 0.5),
        model_version="coupled",
        x0=np.zeros(2),
        previous=previous,
        cost=QuadraticCost(P, R, P, S),
        x_ref=np.vstack((np.zeros(2), target)),
        u_ref=bias[None, :],
        state_bounds=box(10, 2),
        input_bounds=box(10, 2),
        change_bounds=box(10, 2),
    )
    expected = np.linalg.solve(B.T @ P @ B + R + S, B.T @ P @ target + R @ bias + S @ previous)
    controller = LinearMPC()
    plan = controller.solve(problem)
    np.testing.assert_allclose(plan.action, expected, rtol=0, atol=1e-7)
    np.testing.assert_allclose(
        controller.solve(problem, warm_start=plan).action, expected, rtol=0, atol=1e-7
    )
