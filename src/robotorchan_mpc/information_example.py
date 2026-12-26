"""Learning a fixed input gain during regulation and subsequent tracking."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from . import Box, HorizonProblem, LinearDynamics, QuadraticCost
from ._validation import Array, check, scalar
from .estimation import GaussianBelief
from .information import InformationMPC, update_gain


@dataclass(frozen=True)
class LearningRun:
    """Realized trajectory, forecasts and posterior history including the initial prior."""

    states: Array
    inputs: Array
    predictions: Array
    means: Array
    variances: Array
    cost: float
    failure: str | None


def simulate(gain: float, errors: Array, *, weight: float) -> LearningRun:
    """Run one paired-study arm. Only the simulator uses the hidden gain and errors."""
    gain = scalar("gain", gain)
    check("errors", errors, None)
    belief = GaussianBelief(np.array([0.55]), np.array([[0.25**2]]))
    choices = np.array(list(product((-0.5, 0.0, 0.5), repeat=2)))[:, :, None]
    states = [0.0]
    inputs: list[float] = []
    predictions: list[float] = []
    means = [belief.mean[0]]
    variances = [belief.covariance[0, 0]]
    cost = 0.0
    failure = None
    one = np.eye(1)
    bounds = Box(np.array([-1.5]), np.array([1.5]))
    control = Box(np.array([-0.5]), np.array([0.5]))
    rate = Box(-np.ones(1), np.ones(1))
    for k, noise in enumerate(errors):
        model = LinearDynamics(0.7 * one, belief.mean[None, :], 1.0)
        target = np.where(np.arange(k, k + 3) < 5, 0.0, 0.6)[:, None]
        p = HorizonProblem(
            model=model,
            model_version=f"gain/{k}",
            t0=float(k),
            cost=QuadraticCost(one, 0.1 * one, one),
            x_ref=target,
            u_ref=np.zeros((2, 1)),
            previous=np.array([inputs[-1] if inputs else 0.0]),
            x0=np.array([states[-1]]),
            state_bounds=bounds,
            input_bounds=control,
            change_bounds=rate,
        )
        controller = InformationMPC(belief, choices, 0.04**2, weight, deadline_seconds=2.0)
        plan = controller.solve(p)
        action = plan.action
        if action is None or plan.X is None:
            failure = plan.status.name
            break
        predictions.append(float(plan.X[1, 0]))
        inputs.append(float(action[0]))
        base = 0.7 * states[-1]
        observed = base + gain * inputs[-1] + float(noise)
        states.append(observed)
        cost += (observed - float(target[1, 0])) ** 2 + 0.1 * inputs[-1] ** 2
        belief = update_gain(belief, action, observed - base, 0.04**2)
        means.append(belief.mean[0])
        variances.append(belief.covariance[0, 0])
        if abs(observed) > 1.5 + plan.atol:
            failure = "state violation"
            break
    return LearningRun(
        np.array(states),
        np.array(inputs),
        np.array(predictions),
        np.array(means),
        np.array(variances),
        cost,
        failure,
    )
