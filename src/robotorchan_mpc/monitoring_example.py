"""Scripted auxiliary sensor replay for a normalized motor simulation."""

from dataclasses import dataclass

import numpy as np

from . import Box, HorizonProblem, LinearDynamics, LinearPlant, QuadraticCost, SolveStatus
from .linear_mpc import LinearMPC
from .monitoring import Monitor, Selection, Signal, Support, select_action


@dataclass(frozen=True)
class Tick:
    """Ground truth label for evaluation, monitoring evidence and simulated decision."""

    label: str
    signal: Signal
    status: SolveStatus
    proposed: float | None
    selection: Selection
    speed: float


def replay(*, enable_fallback: bool) -> list[Tick]:
    """Inject a bias in a redundant speed channel with an independent primary sensor."""
    if type(enable_fallback) is not bool:
        raise ValueError("explicit boolean required")
    monitor = Monitor(
        np.linspace(0.0, 0.09, 19),
        alpha=0.05,
        score_id="absolute disagreement",
        profile_id="normalized-motor",
    )
    one = np.eye(1)
    model = LinearDynamics(0.8 * one, 0.2 * one, 1.0)
    plant = LinearPlant(model, np.array([0.2]))
    controller = LinearMPC(deadline_seconds=2.0)
    previous = np.zeros(1)
    unit = Box(np.zeros(1), np.ones(1))
    rate = Box(np.array([-0.25]), np.array([0.25]))
    log = []
    # (evaluation label, auxiliary error, age in seconds, operating support)
    stream: list[tuple[str, float | None, int, Support]] = [
        ("normal", 0.01, 0, "in_support"),
        ("false positive", 0.11, 0, "in_support"),
        ("normal", 0.02, 0, "in_support"),
        ("normal", 0.01, 0, "in_support"),
        ("bias", 0.3, 0, "in_support"),
        ("bias", 0.3, 0, "in_support"),
        ("normal", 0.02, 0, "in_support"),
        ("missing", None, 0, "unknown"),
        ("late", 0.02, 1, "in_support"),
        ("unsupported", 0.01, 0, "out_of_support"),
        ("normal", 0.01, 0, "in_support"),
        ("normal", 0.02, 0, "in_support"),
        ("normal", 0.01, 0, "in_support"),
    ]
    for label, error, age, support in stream:
        primary = plant.state
        signal = monitor.step(
            plant.time,
            acquired_at=None if error is None else plant.time - age,
            score=None if error is None else abs(error),
            support=support,
        )
        p = HorizonProblem(
            model=model,
            model_version="motor-v1",
            t0=plant.time,
            x0=primary,
            previous=previous,
            cost=QuadraticCost(one, 0.02 * one, one),
            x_ref=np.full((5, 1), 0.75),
            u_ref=np.zeros((4, 1)),
            state_bounds=unit,
            input_bounds=unit,
            change_bounds=rate,
        )
        plan = controller.solve(p)
        # Application policy reduces drive by 0.2 per tick until zero.
        ramp = np.maximum(previous - 0.2 * np.arange(1, 5)[:, None], 0.0)
        choice = select_action(
            p,
            plan,
            signal,
            fallback_inputs=ramp if enable_fallback else None,
            fallback_id="ramp-down-v1" if enable_fallback else None,
        )
        proposed = plan.action
        log.append(
            Tick(
                label,
                signal,
                plan.status,
                None if proposed is None else float(proposed[0]),
                choice,
                float(primary[0]),
            )
        )
        if choice.action is None:
            break
        previous = choice.action
        plant.step(previous)
    return log
