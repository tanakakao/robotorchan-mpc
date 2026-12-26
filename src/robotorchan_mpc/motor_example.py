"""Receding-horizon speed control from delayed measurements and drive telemetry."""

from dataclasses import dataclass

import numpy as np

from . import Box, HorizonProblem, QuadraticCost
from ._validation import Array, check, snapshot
from .controllers import PlanResult
from .estimation import GaussianBelief, estimate_state
from .linear_mpc import LinearMPC
from .virtual_motor import MotorFault, Reading, VirtualMotor, motor_model


@dataclass(frozen=True)
class Decision:
    """Evidence at decision time, requested plan and resulting physical interval."""

    tick: int
    readings: tuple[Reading, ...]
    estimate: GaussianBelief
    plan: PlanResult
    load: float
    fault: MotorFault
    applied: float | None


@dataclass(frozen=True)
class Replay:
    """Ground truth includes the initial row. A rejected plan has no applied interval."""

    seed: int
    decisions: tuple[Decision, ...]
    states: Array
    final_readings: tuple[Reading, ...]
    failure: str | None


def run_motor(
    loads: Array, faults: tuple[MotorFault, ...], *, seed: int, deadline_seconds: float = 2.0
) -> Replay:
    """Use announced loads, current arrivals and past delivered voltages for feedback."""
    check("loads", loads, None)
    if len(faults) != len(loads) or any(not isinstance(f, MotorFault) for f in faults):
        raise ValueError("one MotorFault per interval required")
    plant = VirtualMotor(seed=seed)
    model = motor_model()
    controller = LinearMPC(deadline_seconds=deadline_seconds)
    prior = GaussianBelief(np.zeros(2), np.diag([0.1, 0.01]))
    y = np.full((len(loads) + 1, 2), np.nan)
    history = np.empty((0, 1))
    states = [plant.state]
    decisions = []
    failure = None
    state_box = Box(np.array([-25.0, -9.0]), np.array([25.0, 9.0]))
    voltage = Box(np.array([-8.0]), np.array([8.0]))
    rate = Box(np.array([-3.0]), np.array([3.0]))
    cost = QuadraticCost(np.diag([1.0, 0.01]), np.array([[0.02]]), np.diag([2.0, 0.01]))
    for k, fault in enumerate(faults):
        arrivals = plant.readings
        for reading in arrivals:
            y[reading.acquired, 0 if reading.channel == "speed" else 1] = reading.value
        estimate = estimate_state(
            model,
            prior,
            history,
            y[: k + 1],
            H=np.eye(2),
            process_covariance=np.diag([1e-4, 1e-5]),
            measurement_covariance=np.diag([0.1**2, 0.03**2]),
            W=loads[:k, None],
        )
        forecast = loads[k : k + 6, None]
        p = HorizonProblem(
            model=model,
            model_version="dc-v1",
            t0=plant.time,
            cost=cost,
            x0=estimate.mean,
            x_ref=np.tile([15.0, 0.0], (len(forecast) + 1, 1)),
            u_ref=np.zeros((len(forecast), 1)),
            previous=history[-1] if k else np.zeros(1),
            state_bounds=state_box,
            input_bounds=voltage,
            change_bounds=rate,
            W=forecast,
        )
        plan = controller.solve(p)
        command = plan.action
        applied = (
            None if command is None else plant.step(float(command[0]), load=loads[k], fault=fault)
        )
        decisions.append(Decision(k, arrivals, estimate, plan, float(loads[k]), fault, applied))
        if applied is None:
            failure = plan.status.name if plan.feasible is None else "rejected plan"
            break
        history = np.vstack((history, [[applied]]))
        states.append(plant.state)
        if (
            np.any(state_box.residual(states[-1][None, :]) > plan.atol)
            or np.any(voltage.residual(history[-1:]) > plan.atol)
            or np.any(rate.residual(history[-1:] - p.previous) > plan.atol)
        ):
            failure = "physical constraint violation"
            break
    return Replay(seed, tuple(decisions), snapshot(np.array(states)), plant.readings, failure)
