"""Independent economic values, sensitivities, terminal inventories and dispatch checks."""

from dataclasses import replace

import numpy as np
import pytest

from robotorchan_mpc import (
    Box,
    HorizonProblem,
    LinearDynamics,
    PlanResult,
    QuadraticCost,
    SolveStatus,
)
from robotorchan_mpc.economic_example import pump_run
from robotorchan_mpc.linear_mpc import LinearMPC
from robotorchan_mpc.nonlinear_mpc import NonlinearMPC, _evaluate
from robotorchan_mpc.uncertainty import evaluate_scenarios


def box(lo, hi):
    return Box(np.full(1, float(lo)), np.full(1, float(hi)))


def problem():
    one = np.eye(1)
    return HorizonProblem(
        model=LinearDynamics(one, one, 1.0),
        model_version="inventory",
        cost=QuadraticCost(
            0 * one,
            one,
            0 * one,
            state_prices=np.array([[1.0], [0.2], [-0.5]]),
            input_prices=np.array([[0.1], [0.9]]),
        ),
        x0=np.ones(1),
        x_ref=np.full((3, 1), 3.0),
        u_ref=np.full((2, 1), 0.4),
        previous=np.zeros(1),
        state_bounds=box(0, 4),
        input_bounds=box(0, 1),
        terminal_bounds=box(2, 2),
    )


@pytest.mark.parametrize("controller", [LinearMPC(), NonlinearMPC()])
def test_analytic_dispatch(controller):
    # u1 = 1-u0. Differentiating gives 4u0-2+0.2+0.1-0.9 = 0.
    plan = controller.solve(problem())
    assert plan.action is not None
    np.testing.assert_allclose(plan.U, [[0.65], [0.35]], atol=1e-7, rtol=0)
    assert plan.objective == pytest.approx(
        0.25**2 + 0.05**2 + 1 + 0.2 * 1.65 - 0.5 * 2 + 0.1 * 0.65 + 0.9 * 0.35, abs=1e-7
    )


def test_full_gradient_including_terminal_value():
    p = problem()
    z = np.array([0.25, 0.42])

    def value(u):
        a, b = u
        return (
            (a - 0.4) ** 2
            + (b - 0.4) ** 2
            + 1
            + 0.2 * (1 + a)
            - 0.5 * (1 + a + b)
            + 0.1 * a
            + 0.9 * b
        )

    h = 1e-5
    fd = [(value(z + h * d) - value(z - h * d)) / (2 * h) for d in np.eye(2)]
    np.testing.assert_allclose(_evaluate(p, z)[1], fd, atol=1e-9, rtol=0)


def test_terminal_validation_and_replay():
    p = problem()
    bad = PlanResult(p, SolveStatus.OPTIMAL, atol=1e-6, X=np.ones((3, 1)), U=np.zeros((2, 1)))
    assert bad.action is None and bad.state_residual[-1, 0] == 1.0
    good = LinearMPC().solve(p)
    report = evaluate_scenarios(good, np.array([[[0.0], [0.1]], [[0.0], [0.0]]]))
    assert report.violations == 1
    assert LinearMPC().solve(replace(p, terminal_bounds=box(4, 4))).action is None
    with pytest.raises(ValueError):
        replace(p, terminal_bounds=box(-1, 1))


@pytest.mark.parametrize(
    "key,bad",
    [
        ("state_prices", np.zeros((2, 1))),
        ("input_prices", np.zeros((3, 1))),
        ("state_prices", np.zeros((3, 2))),
        ("input_prices", np.full((2, 1), np.inf)),
        ("input_prices", np.ones((2, 1), dtype=np.float32)),
    ],
)
def test_invalid_schedules(key, bad):
    p = problem()
    with pytest.raises(ValueError):
        replace(p, cost=replace(p.cost, **{key: bad}))


def test_price_snapshot():
    prices = np.array([[-1.0], [0.2]])
    c = replace(problem().cost, input_prices=prices)
    prices[:] = 100
    assert c.input_prices[0, 0] == -1 and not c.input_prices.flags.writeable


def test_matched_plant_and_bill():
    prices = np.array([0.08, 0.08, 0.36, 0.36, 0.36, 0.12, 0.12, 0.12])
    demand = np.array([1.0, 0.9, 1.0, 1.1, 1.0, 1.0, 0.9, 1.1])
    tracking, economic = (pump_run(prices, demand, economic=a) for a in [False, True])
    for run in (tracking, economic):
        assert run.failure is None
        np.testing.assert_allclose(np.diff(run.inventory), 0.5 * (run.flow - demand), atol=1e-10)
        assert run.inventory[-1] == pytest.approx(2.0, abs=1e-6)
        assert np.all((run.inventory >= 0.5 - 1e-6) & (run.inventory <= 3.5 + 1e-6))
        assert np.all((run.flow >= -1e-6) & (run.flow <= 2 + 1e-6))
        assert np.max(abs(np.diff(run.flow, prepend=1.0))) <= 1 + 1e-6
        assert run.total_usd == pytest.approx(
            sum(0.75 * p * u + 0.005 * u * u for p, u in zip(prices, run.flow, strict=True))
        )
    assert economic.total_usd < tracking.total_usd
    assert np.linalg.norm(economic.inventory - 2) > np.linalg.norm(tracking.inventory - 2)


def test_impossible_demand():
    run = pump_run(np.ones(1), np.array([5.0]), economic=True)
    assert run.failure == SolveStatus.INFEASIBLE and not len(run.flow)


@pytest.mark.parametrize("controller", [LinearMPC(), NonlinearMPC()])
def test_mixed_terminal_limits_and_rates(controller):
    p = replace(
        problem(),
        model=LinearDynamics(np.eye(2), np.eye(2), 1.0),
        cost=QuadraticCost(
            np.zeros((2, 2)),
            np.eye(2),
            np.zeros((2, 2)),
            input_prices=np.array([[-2.0, 0.5], [0.0, 0.5]]),
        ),
        x0=np.zeros(2),
        x_ref=np.zeros((3, 2)),
        u_ref=np.zeros((2, 2)),
        previous=np.zeros(2),
        state_bounds=Box(-np.ones(2), 2 * np.ones(2)),
        input_bounds=Box(np.zeros(2), np.ones(2)),
        change_bounds=Box(-0.6 * np.ones(2), 0.6 * np.ones(2)),
        terminal_bounds=Box(np.array([1.0, 0.4]), np.array([1.0, 0.8])),
    )
    plan = controller.solve(p)
    assert plan.action is not None
    np.testing.assert_allclose(plan.U, [[0.6, 0.2], [0.4, 0.2]], atol=1e-7, rtol=0)


def test_single_stage_equality_only():
    p = replace(
        problem(),
        cost=QuadraticCost(np.eye(1), np.eye(1), np.eye(1)),
        x_ref=np.zeros((2, 1)),
        u_ref=np.zeros((1, 1)),
        terminal_bounds=box(1.3, 1.3),
    )
    plan = NonlinearMPC().solve(p)
    assert plan.action is not None
    np.testing.assert_allclose(plan.action, [0.3], atol=1e-8)
