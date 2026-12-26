"""Causal replay and independent checks at the simulation policy boundary."""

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

pytest.importorskip("robotorchan_anomaly")

from robotorchan_mpc.linear_mpc import LinearMPC
from robotorchan_mpc.monitoring import Monitor, select_action
from robotorchan_mpc.monitoring_example import replay


def monitor(alpha=0.25):
    return Monitor(np.arange(3, dtype=float), alpha=alpha, score_id="absolute", profile_id="normal")


def signal(score=1.0):
    return monitor().step(0.0, acquired_at=0.0, score=score, support="in_support")


def problem():
    one = np.eye(1)
    box = Box(-np.ones(1), np.ones(1))
    return HorizonProblem(
        model=LinearDynamics(one, one, 1.0),
        model_version="integrator",
        x0=np.array([0.5]),
        previous=np.zeros(1),
        cost=QuadraticCost(one, one, one),
        state_bounds=box,
        input_bounds=box,
        x_ref=np.zeros((3, 1)),
        u_ref=np.zeros((2, 1)),
        change_bounds=Box(np.array([-0.4]), np.array([0.4])),
    )


def test_rank_tie_and_boundary():
    assert signal(2.0).p_value == 0.5
    assert signal(2.0).decision == "normal"
    assert signal(2.1).p_value == 0.25
    assert signal(2.1).decision == "alert"
    short = monitor(0.1).step(0.0, acquired_at=0.0, score=4.0, support="in_support")
    assert short.decision == "abstain" and short.reason == "insufficient_calibration"


@pytest.mark.parametrize(
    "acquired,score,support,reason",
    [
        (None, None, "unknown", "missing_score"),
        (-1.0, 4.0, "in_support", "delayed"),
        (0.0, 0.0, "unknown", "unknown_support"),
        (0.0, 0.0, "out_of_support", "out_of_support"),
    ],
)
def test_abstention_never_releases_nominal(acquired, score, support, reason):
    s = monitor().step(0.0, acquired_at=acquired, score=score, support=support)
    assert s.decision == "abstain" and s.reason == reason
    p = problem()
    assert select_action(p, LinearMPC().solve(p), s).action is None


def test_ordering_and_recovery():
    m = monitor()

    def step(t, score, acquired):
        return m.step(t, score=score, acquired_at=acquired, support="in_support")

    for t, score, a in [(0.0, 2.0, 1.0), (0.0, np.inf, 0.0), (0.0, 1.0, None)]:
        with pytest.raises(ValueError):
            step(t, score, a)
    assert step(0.0, 4.0, 0.0).transition is None
    with pytest.raises(ValueError):
        step(0.0, 4.0, 0.0)
    opened = step(1.0, 4.0, 1.0)
    assert opened.transition == "opened" and opened.active_event.opened_at == 1.0
    assert step(2.0, 0.0, 2.0).active_event == opened.active_event
    assert step(3.0, 0.0, 2.0).p_value is None
    assert step(4.0, 0.0, 4.0).active_event is not None
    assert step(5.0, 0.0, 5.0).active_event is not None
    closed = step(6.0, 0.0, 6.0)
    assert closed.transition == "closed" and closed.active_event is None


@pytest.mark.parametrize(
    "status",
    [
        SolveStatus.TIMEOUT,
        SolveStatus.INFEASIBLE,
        SolveStatus.NUMERICAL_FAILURE,
        SolveStatus.UNKNOWN,
    ],
)
def test_explicit_policy_and_provenance(status):
    p = problem()
    plan = PlanResult(p, status, atol=1e-6)
    assert select_action(p, plan, signal()).action is None
    fallback = np.array([[-0.25], [-0.2]])
    choice = select_action(p, plan, signal(), fallback_inputs=fallback, fallback_id="reduce")
    fallback[:] = 1
    assert choice.mode == "fallback" and choice.reason == status.name and choice.source == "reduce"
    assert choice.fallback_check.feasible and choice.fallback_check.action is None
    np.testing.assert_allclose(choice.fallback_check.X[:, 0], [0.5, 0.25, 0.05])
    assert choice.action[0] == -0.25 and not choice.action.flags.writeable
    assert plan.action is None


@pytest.mark.parametrize(
    "inputs",
    [
        [[0.41], [0.2]],
        [[0.35], [0.35]],
        [[0.1], [-0.4]],
        [[0.0], [np.nan]],
        [[0.0]],
        [[0.0], [1.1]],
    ],
)
def test_block_bad_fallback_including_tail(inputs):
    p = problem()
    plan = LinearMPC().solve(p)
    assert plan.action is not None
    result = select_action(
        p, plan, signal(4.0), fallback_inputs=np.array(inputs), fallback_id="test"
    )
    assert result.mode == "blocked" and result.action is None


def test_terminal_limit_and_stale_proposals():
    p = replace(problem(), terminal_bounds=Box(np.zeros(1), np.zeros(1)))
    plan = LinearMPC().solve(p)
    choice = select_action(
        p, plan, signal(4.0), fallback_inputs=np.zeros((2, 1)), fallback_id="hold"
    )
    assert choice.action is None and not choice.fallback_check.feasible
    with pytest.raises(ValueError):
        select_action(replace(p), plan, signal())
    with pytest.raises(ValueError):
        select_action(p, plan, replace(signal(), timestamp=-1.0))
    with pytest.raises(ValueError):
        select_action(p, plan, signal(4.0), fallback_inputs=np.zeros((2, 1)))


def test_motor_replay():
    log = replay(enable_fallback=True)
    assert len(log) == 13
    assert log[1].label == "false positive" and log[1].signal.active_event is None
    assert log[5].signal.transition == "opened" and log[12].signal.transition == "closed"
    assert [t.signal.reason for t in log[7:10]] == ["missing_score", "delayed", "out_of_support"]
    assert [t.selection.mode for t in log] == ["nominal", "fallback", "nominal", "nominal"] + [
        "fallback"
    ] * 8 + ["nominal"]
    speed, previous = 0.2, 0.0
    for t in log:
        assert t.status == SolveStatus.OPTIMAL
        assert t.speed == pytest.approx(speed)
        applied = t.selection.action[0]
        assert 0 <= applied <= 1 and abs(applied - previous) <= 0.250001
        if t.selection.mode == "fallback":
            assert applied == pytest.approx(max(previous - 0.2, 0))
        else:
            assert applied == t.proposed
        speed = 0.8 * speed + 0.2 * applied
        assert 0 <= speed <= 1
        previous = applied
    stopped = replay(enable_fallback=False)
    assert len(stopped) == 2 and stopped[-1].selection.action is None
