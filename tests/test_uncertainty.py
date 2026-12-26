"""Independent chance, reachable-set and held-out trajectory checks."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from robotorchan_mpc import Box, HorizonProblem, LinearDynamics, QuadraticCost, SolveStatus
from robotorchan_mpc.linear_mpc import LinearMPC
from robotorchan_mpc.nonlinear_mpc import NonlinearMPC
from robotorchan_mpc.uncertainty import FeedbackTube, evaluate_scenarios, gaussian_margin


def problem(tube: FeedbackTube | None = None) -> HorizonProblem:
    one = np.eye(1)
    return HorizonProblem(
        model=LinearDynamics(one, one, 1.0),
        model_version="integrator",
        x0=np.zeros(1),
        previous=np.zeros(1),
        state_bounds=Box(-one[0], one[0]),
        input_bounds=Box(-0.8 * one[0], 0.8 * one[0]),
        change_bounds=Box(-0.6 * one[0], 0.6 * one[0]),
        x_ref=1.4 * np.ones((4, 1)),
        u_ref=np.zeros((3, 1)),
        cost=QuadraticCost(one, 0.02 * one, 2 * one),
        tube=tube,
    )


def test_scalar_chance_and_singular_covariance() -> None:
    a = np.array([1.0, -1.0])
    # Var(X-Y)=4+1-2=3. Standard normal 95th percentile.
    offset = gaussian_margin(a, np.array([[4.0, 1.0], [1.0, 1.0]]), 0.05)
    assert offset == pytest.approx(1.6448536269514722 * np.sqrt(3), abs=1e-12)
    assert gaussian_margin(a, np.ones((2, 2)), 0.05) == 0
    assert gaussian_margin(a, np.eye(2), 0.95) < 0


def test_correlated_gaussian_allocation() -> None:
    # One common disturbance throughout. F=0.5, so e3=(1+.5+.25)*w.
    p = problem(FeedbackTube(np.array([[-0.5]]), "gaussian", 0.01 * np.ones((3, 3)), risk=0.18))
    m = p.margins
    assert m.tail_probability == pytest.approx(0.01)
    scale = 2.3263478740408408 * 0.1
    np.testing.assert_allclose(
        m.state[:, 0], np.array([0, 1, 1.5, 1.75]) * scale, atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        m.control[:, 0], np.array([0, 0.5, 0.75]) * scale, atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(m.change[:, 0], np.array([0, 0.5, 0.25]) * scale, atol=1e-13, rtol=0)
    assert replace(p, change_bounds=None).margins.tail_probability == pytest.approx(0.015)


def test_box_tube_and_vertices() -> None:
    K = np.array([[-0.5]])
    tube = FeedbackTube(K, "box", np.array([0.1]))
    p = problem(tube)
    assert tube.invariant_box(p.model, np.array([0.2]))
    assert not tube.invariant_box(p.model, np.array([0.19]))
    vertices = np.array(list(product([-0.1, 0.1], repeat=3)))[:, :, None]
    scenario = problem(FeedbackTube(K, "scenarios", vertices))
    np.testing.assert_allclose(p.margins.state[:, 0], [0, 0.1, 0.15, 0.175])
    np.testing.assert_allclose(p.margins.change[:, 0], [0, 0.05, 0.075])
    for attr in ("state", "control", "change"):
        np.testing.assert_allclose(getattr(p.margins, attr), getattr(scenario.margins, attr))
    solver = LinearMPC()
    plan = solver.solve(p)
    assert plan.action is not None
    np.testing.assert_allclose(plan.X[:, 0], [0, 0.6, 0.85, 0.825], atol=1e-6)
    assert evaluate_scenarios(plan, vertices).violations == 0
    np.testing.assert_allclose(solver.solve(scenario).U, plan.U, atol=1e-7)
    nominal = solver.solve(problem())
    assert replace(nominal, problem=p).action is None
    assert evaluate_scenarios(nominal, vertices).violations > 0


def test_active_input_and_change_tightening() -> None:
    p = problem(FeedbackTube(np.array([[-0.5]]), "box", np.array([0.1])))
    wide = Box(np.array([-10.0]), np.array([10.0]))
    p = replace(p, state_bounds=wide, x_ref=np.full((4, 1), 8.0))
    controller = LinearMPC()
    np.testing.assert_allclose(controller.solve(p).U[:, 0], [0.6, 0.75, 0.725], atol=1e-6)
    rate_only = replace(p, input_bounds=wide)
    np.testing.assert_allclose(controller.solve(rate_only).U[:, 0], [0.6, 1.15, 1.675], atol=1e-6)


def test_held_out_and_exact_interval() -> None:
    K = np.array([[-0.5]])
    controller = LinearMPC()
    paths = np.random.default_rng(31).normal(0, 0.08, (5000, 3, 1))
    nominal = evaluate_scenarios(controller.solve(problem()), paths)
    assert nominal.rate > 0.4
    for tube in (
        FeedbackTube(K, "gaussian", 0.08**2 * np.eye(3), risk=0.1),
        FeedbackTube(K, "scenarios", np.random.default_rng(17).normal(0, 0.08, (100, 3, 1))),
    ):
        report = evaluate_scenarios(controller.solve(problem(tube)), paths)
        assert report.total == 5000
        assert report.interval[0] <= report.violations / 5000 <= report.interval[1] < 0.1
    zero = evaluate_scenarios(controller.solve(problem()), np.zeros((10, 3, 1)))
    assert zero.interval == pytest.approx((0, 1 - 0.025**0.1), abs=1e-10)


def test_empty_box_and_rejections() -> None:
    K = np.zeros((1, 1))
    p = problem(FeedbackTube(K, "box", np.array([1.1])))
    plan = LinearMPC().solve(p)
    assert plan.status is SolveStatus.INFEASIBLE and plan.action is None
    with pytest.raises(ValueError):
        evaluate_scenarios(plan, np.zeros((1, 3, 1)))
    with pytest.raises(ValueError):
        NonlinearMPC().solve(p)
    with pytest.raises(ValueError):
        problem(FeedbackTube(K, "scenarios", np.zeros((1, 2, 1))))
    with pytest.raises(ValueError):
        FeedbackTube(K, "box", np.array([-0.1]))
    with pytest.raises(ValueError):
        problem(FeedbackTube(K, "gaussian", -np.eye(3), risk=0.1))
    with pytest.raises(ValueError):
        problem(FeedbackTube(K, "gaussian", np.eye(3), risk=0))


def test_multistate_response_with_known_forcing() -> None:
    A = np.array([[0.8, 0.15], [-0.2, 0.6]])
    B = np.array([[0.25], [0.5]])
    K = np.array([[-0.2, -0.3]])
    model = LinearDynamics(A, B, 0.25, B)
    paths = np.random.default_rng(44).uniform(-0.04, 0.04, (15, 3, 2))
    tube = FeedbackTube(K, "scenarios", paths)
    p = replace(
        problem(),
        model=model,
        tube=tube,
        x0=np.zeros(2),
        cost=QuadraticCost(np.eye(2), np.eye(1), np.eye(2)),
        W=np.array([[0.1], [-0.2], [0.3]]),
        x_ref=np.ones((4, 2)),
        state_bounds=Box(-np.ones(2), np.ones(2)),
    )
    plan = LinearMPC().solve(p)
    assert plan.action is not None
    assert evaluate_scenarios(plan, paths).violations == 0
    errors = []
    for path in paths:
        state = p.x0
        trajectory = [state]
        for k, noise in enumerate(path):
            u = plan.U[k] + K @ (state - plan.X[k])
            state = model.step(state, u, w=p.W[k]) + noise
            trajectory.append(state)
        errors.append(trajectory - plan.X)
    np.testing.assert_allclose(np.max(np.abs(errors), axis=0), p.margins.state, atol=1e-7, rtol=0)
