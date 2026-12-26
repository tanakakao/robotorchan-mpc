"""Independent decision, score and censoring checks."""

import numpy as np
import pytest
from scipy.stats import t

from robotorchan_mpc import Box, HorizonProblem, LinearDynamics, QuadraticCost
from robotorchan_mpc.benchmark import _episode, _interval, benchmark
from robotorchan_mpc.linear_mpc import LinearMPC
from robotorchan_mpc.nonlinear_mpc import NonlinearMPC


@pytest.mark.parametrize("controller", [LinearMPC(), NonlinearMPC(), None])
def test_one_step(controller):
    model = LinearDynamics(np.eye(2), np.array([[1.0], [0.0]]), 0.2)
    box = Box(-np.ones(1), np.ones(1))
    p = HorizonProblem(
        model=model,
        model_version="analytic",
        x0=np.array([0.3, 0.0]),
        previous=np.zeros(1),
        cost=QuadraticCost(np.diag([4.0, 1.0]), np.array([[0.2]]), np.eye(2)),
        x_ref=np.zeros((2, 2)),
        u_ref=np.zeros((1, 1)),
        input_bounds=box,
        change_bounds=box,
        state_bounds=Box(-np.ones(2), np.ones(2)),
    )
    # Differentiate 0.2 u² + (0.3 + u)². Hidden disturbance enters after u = -0.25.
    gain = np.array([[1 / 1.2, 0.0]])
    trial = _episode(model, p, gain, controller, np.array([[0.02, 0.0]]), 2.0)
    assert trial.failure is None
    assert trial.metrics["cost"] == pytest.approx(0.36 + 0.2 * 0.25**2 + 0.07**2, abs=1e-7)
    assert trial.metrics["moves"] == pytest.approx(0.25**2, abs=1e-7)
    assert trial.metrics["itae"] == pytest.approx(0.07 * 0.04, abs=1e-7)
    bad = _episode(model, p, gain, controller, np.array([[2.0, 0.0], [0.0, 0.0]]), 2.0)
    assert bad.failure == "STATE" and len(bad.seconds) == 1 and not bad.metrics
    assert bad.excess == pytest.approx(1.05)


def test_pairs_and_censoring():
    # Development seeds are disjoint from the archived evaluation.
    from robotorchan_mpc.benchmark import _panel

    for arms in _panel([15000, 15001], 2.0).values():
        for row in arms.values():
            assert row["attempts"] == 20 and not row["failures"]
            assert row["seconds_p50_p95_p99"] == sorted(row["seconds_p50_p95_p99"])
        assert abs(arms["slsqp"]["cost_minus_osqp_ci95"][0]) < 1e-4
    for arms in benchmark(episodes=2, deadline_seconds=1e-12)["results"].values():
        for row in arms.values():
            assert row["failures"] == {"TIMEOUT": 2} and row["attempts"] == 2
            assert "mean_ci95" not in row and "cost_minus_osqp_ci95" not in row


def test_intervals_and_arguments():
    half = t.ppf(0.975, 2) / np.sqrt(3)
    assert _interval([1.0, 2.0, 3.0]) == pytest.approx([2.0, 2.0 - half, 2.0 + half])
    for kwargs in ({"episodes": 1}, {"episodes": True}, {"deadline_seconds": None}):
        with pytest.raises(ValueError):
            benchmark(**kwargs)
