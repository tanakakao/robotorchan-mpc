"""Normalized tracking near a state limit with hidden additive disturbances."""

import numpy as np

from . import Box, HorizonProblem, LinearDynamics, QuadraticCost
from ._validation import Array, check
from .linear_mpc import LinearMPC
from .tuning import Episode, Settings
from .uncertainty import FeedbackTube

MANUAL = tuple(
    Settings(q, h, r)
    for q, h, r in (
        (1.0, 2, 0.0),
        (10.0, 2, 0.0),
        (100.0, 2, 0.0),
        (1.0, 4, 0.05),
        (10.0, 4, 0.05),
        (100.0, 4, 0.05),
        (10.0, 6, 0.10),
        (100.0, 6, 0.10),
    )
)


def evaluate_panel(
    settings: Settings, paths: Array, *, deadline_seconds: float = 2.0
) -> tuple[Episode, ...]:
    """Reset for each path. Each row contains only realized additive state errors."""
    check("paths", paths, None, None)
    controller = LinearMPC(deadline_seconds=deadline_seconds)
    one = np.eye(1)
    model = LinearDynamics(0.85 * one, 0.4 * one, 1.0)
    q = settings.ratio * one
    cost = QuadraticCost(q, one, q)
    n = settings.horizon
    tube = FeedbackTube(-one, "box", np.array([settings.radius]))
    unit = Box(-np.ones(1), np.ones(1))
    rate = Box(np.array([-0.45]), np.array([0.45]))
    episodes = []
    for path in paths:
        x = np.array([0.35])
        previous = np.zeros(1)
        loss = 0.0
        failure = None
        for k, error in enumerate(path):
            p = HorizonProblem(
                model=model,
                model_version="normalized-v1",
                cost=cost,
                x0=x,
                previous=previous,
                t0=float(k),
                x_ref=np.full((n + 1, 1), 0.95),
                u_ref=np.zeros((n, 1)),
                state_bounds=unit,
                input_bounds=unit,
                change_bounds=rate,
                tube=tube,
            )
            plan = controller.solve(p)
            u = plan.action
            if u is None:
                failure = plan.status.name if plan.feasible is None else "plan rejected"
                break
            x = model.step(x, u) + error
            loss += float((x[0] - 0.95) ** 2 + 0.04 * u[0] ** 2 + 0.08 * (u[0] - previous[0]) ** 2)
            previous = u
            if abs(x[0]) > 1 + controller.atol:
                failure = "state violation"
                break
        episodes.append(Episode(loss, failure))
    return tuple(episodes)
