"""Independent Gaussian references and the finite-action simulation boundary."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from robotorchan_mpc import Box, HorizonProblem, LinearDynamics, QuadraticCost, SolveStatus

pytest.importorskip("torch")

from robotorchan_mpc.estimation import GaussianBelief
from robotorchan_mpc.information import InformationMPC, update_gain
from robotorchan_mpc.information_example import simulate

pytestmark = pytest.mark.gp


def setup_case():
    belief = GaussianBelief(np.array([0.5]), np.array([[0.09]]))
    candidates = np.array(list(product((-0.5, 0.0, 0.5), repeat=2)))[:, :, None]
    controller = InformationMPC(belief, candidates, 0.0025, 0.2)
    one = np.eye(1)
    box = Box(-np.ones(1), np.ones(1))
    p = HorizonProblem(
        model=LinearDynamics(0.7 * one, 0.5 * one, 1.0),
        model_version="test",
        cost=QuadraticCost(one, 0.1 * one, one),
        x0=np.zeros(1),
        previous=np.zeros(1),
        state_bounds=box,
        input_bounds=box,
        x_ref=np.zeros((3, 1)),
        u_ref=np.zeros((2, 1)),
    )
    return controller, p


def test_joint_information_and_posterior():
    mu = np.array([0.2, -0.1])
    P = np.array([[0.4, 0.12], [0.12, 0.3]])
    belief = GaussianBelief(mu, P)
    U = np.array([[0.2, 0.5], [0.2, 0.5], [-0.4, 0.8]])
    y = np.array([0.1, 0.3, -0.4])
    R = 0.03
    # Repeated inputs share the same unknown parameter.
    controller = InformationMPC(belief, U[None], R, 1.0)

    def entropy(A):
        return 0.5 * np.linalg.slogdet(np.eye(len(A)) + A @ P @ A.T / R)[1]

    expected = (entropy(U[:1]) + entropy(U)) / 2
    np.testing.assert_allclose(controller.information(), [expected], atol=1e-12, rtol=0)
    current = belief
    for u, obs in zip(U, y, strict=True):
        current = update_gain(current, u, obs, R)
    precision = np.linalg.inv(P) + U.T @ U / R
    np.testing.assert_allclose(current.covariance, np.linalg.inv(precision), atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        current.mean,
        np.linalg.solve(precision, np.linalg.solve(P, mu) + U.T @ y / R),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_array_equal(belief.mean, mu)


@pytest.mark.parametrize("weight", [0.0, 0.2])
def test_independent_minimum_and_physical_objective(weight):
    c, p = setup_case()
    values = []
    for a, b in c.sequences[:, :, 0]:
        x1 = 0.5 * a
        x2 = 0.7 * x1 + 0.5 * b
        cost = x1**2 + x2**2 + 0.1 * (a * a + b * b)
        reward = 0.25 * (np.log1p(36 * a * a) + np.log1p(36 * (a * a + b * b)))
        values.append((cost - weight * reward, cost))
    index = int(np.argmin([v[0] for v in values]))
    plan = replace(c, weight=weight).solve(p)
    assert plan.action is not None and plan.iterations == 9
    np.testing.assert_array_equal(plan.U, c.sequences[index])
    assert plan.objective == pytest.approx(values[index][1])
    assert abs(plan.action[0]) == (0.5 if weight else 0.0)


def test_constraints_and_deadline():
    c, p = setup_case()
    zero = Box(np.zeros(1), np.zeros(1))
    restricted = replace(p, change_bounds=zero)
    np.testing.assert_array_equal(c.solve(restricted).U, np.zeros((2, 1)))
    empty = replace(c, sequences=c.sequences[:1]).solve(restricted)
    assert empty.action is None and empty.status == SolveStatus.INFEASIBLE
    timeout = replace(c, deadline_seconds=1e-15).solve(p)
    assert timeout.action is None and timeout.status == SolveStatus.TIMEOUT
    terminal = replace(p, terminal_bounds=zero)
    np.testing.assert_array_equal(c.solve(terminal).U, np.zeros((2, 1)))


@pytest.mark.parametrize(
    "key,bad",
    [
        ("weight", -1.0),
        ("weight", np.inf),
        ("noise_variance", 0.0),
        ("noise_variance", np.nan),
        ("deadline_seconds", 0.0),
        ("sequences", np.ones((1, 2, 1), dtype=np.float32)),
        ("sequences", np.full((1, 2, 1), np.inf)),
        ("sequences", np.zeros((0, 2, 1))),
    ],
)
def test_invalid_settings(key, bad):
    c, _ = setup_case()
    with pytest.raises(ValueError):
        replace(c, **{key: bad})


def test_mismatched_snapshot():
    c, p = setup_case()
    with pytest.raises(ValueError):
        replace(c, belief=GaussianBelief(np.ones(1), np.zeros((1, 1))))
    with pytest.raises(ValueError):
        replace(c, belief=GaussianBelief(np.ones(1), np.eye(1))).solve(p)
    with pytest.raises(ValueError):
        replace(c, sequences=c.sequences[:, :1]).solve(p)


def test_matched_learning_and_causality():
    noise = np.zeros(10)
    nominal = simulate(0.85, noise, weight=0.0)
    active = simulate(0.85, noise, weight=0.16)
    assert active.variances[1] < nominal.variances[1]
    assert abs(active.means[1] - 0.85) < abs(nominal.means[1] - 0.85)
    for run in (nominal, active):
        assert run.failure is None
        np.testing.assert_allclose(run.states[1:], 0.7 * run.states[:-1] + 0.85 * run.inputs)
        np.testing.assert_allclose(
            run.predictions, 0.7 * run.states[:-1] + run.means[:-1] * run.inputs
        )
        error = run.states[1:] - np.where(np.arange(1, 11) < 5, 0.0, 0.6)
        assert run.cost == pytest.approx(error @ error + 0.1 * (run.inputs @ run.inputs))
    noise[3:] = 0.03
    altered = simulate(0.85, noise, weight=0.16)
    np.testing.assert_array_equal(active.inputs[:4], altered.inputs[:4])
    np.testing.assert_array_equal(active.means[:4], altered.means[:4])
    np.testing.assert_array_equal(active.predictions[:4], altered.predictions[:4])


def test_actual_state_violation_stops_run():
    run = simulate(0.85, np.array([2.0, 0.0]), weight=0.0)
    assert run.failure == "state violation" and len(run.inputs) == 1 and run.cost == 4.0
