"""Physical feasibility is independent of reported optimality and simulation state."""

from dataclasses import replace

import numpy as np
import pytest

from robotorchan_mpc import (
    Box,
    Controller,
    HorizonProblem,
    LinearDynamics,
    LinearPlant,
    PlanResult,
    QuadraticCost,
    SolveStatus,
)


@pytest.fixture
def problem() -> HorizonProblem:
    one = np.eye(1)
    return HorizonProblem(
        model=LinearDynamics(one, one, 0.5),
        model_version="integrator-1",
        cost=QuadraticCost(one, one, 2 * one, one),
        x0=np.zeros(1),
        x_ref=np.array([[0.0], [1.0], [2.0]]),
        u_ref=np.zeros((2, 1)),
        previous=np.zeros(1),
        state_bounds=Box(np.array([-1.0]), np.array([2.0])),
        input_bounds=Box(np.array([-2.0]), np.array([2.0])),
        change_bounds=Box(np.array([-1.0]), np.array([1.0])),
    )


class FixedProposal:
    """Test double reporting success for a hand-written candidate."""

    def solve(self, problem: HorizonProblem) -> PlanResult:
        return PlanResult(
            problem,
            SolveStatus.OPTIMAL,
            atol=1e-12,
            X=np.array([[0.0], [1.0], [2.0]]),
            U=np.ones((2, 1)),
            iterations=3,
            solve_seconds=0.01,
        )


def test_plan_does_not_actuate(problem: HorizonProblem) -> None:
    plant = LinearPlant(problem.model, problem.x0)
    controller: Controller = FixedProposal()
    plan = controller.solve(problem)
    assert plan.feasible and plan.objective == 3.0
    assert plan.problem.model_version == "integrator-1"
    np.testing.assert_array_equal(plan.action, [1])
    assert plan.action is not None
    plan.action.fill(99)
    np.testing.assert_array_equal(plan.action, [1])
    assert plant.time == 0.0
    np.testing.assert_array_equal(plant.state, [0])
    plant.step(np.array([0.25]))
    np.testing.assert_array_equal(plant.state, [0.25])
    assert plant.time == 0.5
    np.testing.assert_array_equal(problem.x0, [0])


@pytest.mark.parametrize("status", [s for s in SolveStatus if s is not SolveStatus.OPTIMAL])
def test_no_action_even_for_feasible_candidate(
    problem: HorizonProblem, status: SolveStatus
) -> None:
    plan = replace(FixedProposal().solve(problem), status=status)
    assert plan.feasible and plan.action is None
    if status is not SolveStatus.FEASIBLE_SUBOPTIMAL:
        failure = PlanResult(problem, status, atol=0.0)
        assert failure.action is None and failure.feasible is None and failure.objective is None


def test_reject_false_success(problem: HorizonProblem) -> None:
    plan = FixedProposal().solve(problem)
    limit = Box(-np.ones(1), np.ones(1))
    candidates = [
        replace(plan, X=np.array([[0.0], [0.9], [2.0]])),  # wrong dynamics
        replace(plan, problem=replace(problem, x0=np.array([0.1]))),
        replace(plan, problem=replace(problem, previous=np.array([-0.1]))),
        replace(plan, problem=replace(problem, state_bounds=limit)),  # terminal violation
        replace(plan, problem=replace(problem, state_bounds=Box(np.ones(1), np.array([2.0])))),
        replace(plan, problem=replace(problem, input_bounds=Box(-np.ones(1), np.zeros(1)))),
        replace(plan, X=np.array([[0.0], [1.0], [0.0]]), U=np.array([[1.0], [-1.0]])),
    ]
    for candidate in candidates:
        assert candidate.status is SolveStatus.OPTIMAL
        assert candidate.feasible is False and candidate.action is None
    np.testing.assert_allclose(candidates[0].dynamics_residual, [[0], [-0.1], [0.1]], atol=1e-15)
    np.testing.assert_array_equal(candidates[-1].change_residual, [[0], [1]])


def test_snapshot_with_known_disturbances(problem: HorizonProblem) -> None:
    W = np.array([[1.0], [-1.0]])
    p = replace(problem, model=replace(problem.model, E=np.eye(1)), W=W, change_bounds=None)
    U = np.zeros((2, 1))
    X = np.array([[0.0], [1.0], [0.0]])
    W.fill(0)
    plan = PlanResult(p, SolveStatus.OPTIMAL, X=X, U=U, atol=0)
    X.fill(99)
    U.fill(99)
    assert plan.feasible and plan.change_residual is None
    np.testing.assert_array_equal(plan.action, [0])
    np.testing.assert_array_equal(plan.X[:, 0], [0, 1, 0])
    with pytest.raises(ValueError):
        plan.U.setflags(write=True)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("atol", -1.0),
        ("atol", np.nan),
        ("iterations", -1),
        ("solve_seconds", np.inf),
        ("X", np.ones((2, 1))),
        ("U", np.ones(2)),
        ("U", np.full((2, 1), np.nan)),
        ("status", "solved"),
        ("U", None),
    ],
)
def test_invalid_result(problem: HorizonProblem, field: str, bad: object) -> None:
    with pytest.raises(ValueError):
        replace(FixedProposal().solve(problem), **{field: bad})


def test_problem_dimensions(problem: HorizonProblem) -> None:
    with pytest.raises(ValueError):
        replace(problem, model_version="")
    with pytest.raises(ValueError):
        replace(problem, x_ref=np.ones((2, 1)))
    with pytest.raises(ValueError):
        replace(problem, previous=np.ones(2))
    with pytest.raises(ValueError):
        replace(problem, u_ref=np.empty((0, 1)))
    with pytest.raises(ValueError):
        replace(problem, change_bounds=Box(np.zeros(2), np.ones(2)))
    with pytest.raises(ValueError):
        PlanResult(problem, SolveStatus.OPTIMAL, atol=0)


def test_explicit_residual_tolerance(problem: HorizonProblem) -> None:
    plan = FixedProposal().solve(problem)
    candidate = replace(plan, X=np.array([[0.0], [1.0], [2.0 + 1e-10]]))
    assert not candidate.feasible and candidate.action is None
    assert replace(candidate, atol=1e-9).feasible


def test_nonfinite_cost_cannot_produce_an_action(problem: HorizonProblem) -> None:
    with pytest.raises(FloatingPointError):
        PlanResult(
            problem, SolveStatus.OPTIMAL, X=np.zeros((3, 1)), U=np.full((2, 1), 1e200), atol=0
        )
