"""Optional, serialized anomaly monitoring and simulation-only control arbitration."""

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from robotorchan_anomaly import AlarmEvent, EventTracker, RankCalibrator

from ._validation import Array, check, scalar, snapshot
from .controllers import HorizonProblem, PlanResult, SolveStatus

Decision = Literal["normal", "alert", "abstain"]
Support = Literal["unknown", "in_support", "out_of_support"]


@dataclass(frozen=True)
class Signal:
    """Evidence available at a decision tick, with event state after this sample."""

    timestamp: float
    acquired_at: float | None
    decision: Decision
    support: Support
    reason: str
    p_value: float | None
    active_event: AlarmEvent | None
    transition: Literal["opened", "closed"] | None
    score_id: str
    profile_id: str


class Monitor:
    """One diagnostic stream. Only a fresh supported score may clear an alarm."""

    def __init__(
        self,
        reference: Array,
        *,
        alpha: float,
        score_id: str,
        profile_id: str,
        window: int = 3,
        required: int = 2,
        clear_after: int = 3,
    ) -> None:
        self._calibrator = RankCalibrator(
            alpha=scalar("alpha", alpha), score_id=score_id, profile_id=profile_id
        ).fit(check("reference", reference, None))
        self._events = EventTracker(window=window, required=required, clear_after=clear_after)
        self._last: float | None = None

    def step(
        self, timestamp: float, *, acquired_at: float | None, score: float | None, support: Support
    ) -> Signal:
        """Consume one tick in seconds. Use None for absence and abstain on late data."""
        now = scalar("timestamp", timestamp)
        if self._last is not None and now <= self._last:
            raise ValueError("decision times must strictly increase")
        if support not in ("in_support", "out_of_support", "unknown"):
            raise ValueError("invalid support")
        if acquired_at is not None:
            acquired_at = scalar("acquired_at", acquired_at)
            if acquired_at > now:
                raise ValueError("future sample")
        if score is not None:
            if acquired_at is None:
                raise ValueError("a score requires its acquisition time")
            score = scalar("score", score)
        fresh = acquired_at == now and score is not None
        result = self._calibrator.detect(
            np.array([score if fresh else np.nan], dtype=np.float64), support=support
        )
        decision = cast(Decision, str(result.decision[0]))
        reason = str(result.reason[0])
        if score is not None and acquired_at != now:
            reason = "delayed"
        elif fresh and support == "unknown":
            decision, reason = "abstain", "unknown_support"
        update = self._events.step(str(now), decision, timestamp=now)
        self._last = now
        return Signal(
            now,
            acquired_at,
            decision,
            support,
            reason,
            float(result.p_value[0]) if fresh else None,
            self._events.active_event,
            update.transition,
            result.score_id,
            result.profile_id,
        )


@dataclass(frozen=True)
class Selection:
    """A proposed action with provenance, or no proposal. Never actuates a plant."""

    mode: Literal["nominal", "fallback", "blocked"]
    action: Array | None
    reason: str
    source: str | None
    fallback_check: PlanResult | None = None


def select_action(
    problem: HorizonProblem,
    plan: PlanResult,
    signal: Signal,
    *,
    fallback_inputs: Array | None = None,
    fallback_id: str | None = None,
) -> Selection:
    """Use a current accepted plan or independently check a named full fallback sequence."""
    if plan.problem is not problem or signal.timestamp != problem.t0:
        raise ValueError("plan and monitor must match the current decision")
    if (fallback_inputs is None) != (fallback_id is None) or (
        fallback_id is not None and (not isinstance(fallback_id, str) or not fallback_id.strip())
    ):
        raise ValueError("supply both fallback_inputs and a nonempty fallback_id")
    if signal.decision != "normal" or signal.support != "in_support":
        reason = signal.reason or signal.decision
    elif signal.active_event is not None:
        reason = "active_event"
    elif plan.action is None:
        reason = plan.status.name if plan.status != SolveStatus.OPTIMAL else "infeasible_candidate"
    else:
        return Selection("nominal", snapshot(plan.action), "accepted", problem.model_version)
    if fallback_inputs is None:
        return Selection("blocked", None, reason, None)

    # Score only for feasibility. The fallback was not optimized by the solver.
    try:
        U = check("fallback_inputs", fallback_inputs, *problem.u_ref.shape)
        X = problem.model.rollout(problem.x0, U, W=problem.W, t0=problem.t0)
        slack = None
        if problem.soft_state_bounds is not None:
            slack = np.maximum(problem.soft_state_bounds.residual(X), 0.0)
        checked = PlanResult(
            problem, SolveStatus.UNKNOWN, atol=min(plan.atol, 1e-6), X=X, U=U, slack=slack
        )
    except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
        return Selection("blocked", None, reason + " / invalid fallback", fallback_id)
    if not checked.feasible or checked.U is None:
        return Selection("blocked", None, reason + " / infeasible fallback", fallback_id, checked)
    return Selection("fallback", snapshot(checked.U[0]), reason, fallback_id, checked)
