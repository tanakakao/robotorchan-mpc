"""Matched simulated regulation after an unannounced constant load change."""

from dataclasses import dataclass

import numpy as np
import torch
from gpytorch.kernels import RBFKernel
from gpytorch.likelihoods import GaussianLikelihood
from robotorchan.models import SingleTaskVariationalGP
from robotorchan.models.temporal import StreamingVariationalGP

from . import Box, HorizonProblem, LinearDynamics, QuadraticCost
from ._validation import Array, check
from .adaptation import AdaptiveResidual, UpdateResult
from .nonlinear_mpc import NonlinearMPC


def regulator(*, budget_seconds: float = 1.0) -> AdaptiveResidual:
    """Initialize a single broad residual basis with ten zero-load calibration readings."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(39)
        Z = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
        kernel = RBFKernel().double()
        kernel.lengthscale = Z.new_tensor(3.0)
        noise = GaussianLikelihood().double()
        noise.noise = Z.new_tensor(0.0009)
        base = SingleTaskVariationalGP(Z, inducing_points=Z, likelihood=noise, covar_module=kernel)
        base.eval()
        model = StreamingVariationalGP(base)
        model.append_observations(Z.repeat(10, 1), Z.new_zeros((10, 1)))
    baseline = LinearDynamics(np.array([[0.8]]), np.array([[0.5]]), 1.0)
    domain = Box(-2 * np.ones(2), 2 * np.ones(2))
    return AdaptiveResidual(baseline, model, domain, name="load", budget_seconds=budget_seconds)


@dataclass(frozen=True)
class Trace:
    """Completed states, applied inputs and decision history up to the first failure."""

    states: Array
    inputs: Array
    versions: list[str]
    updates: list[UpdateResult]
    failure: str | None


def simulate(disturbances: Array, *, adaptive: bool) -> Trace:
    """Apply a load of 0.18 from transition 3, observing the state after each action."""
    check("disturbances", disturbances, None)
    learner = regulator()
    controller = NonlinearMPC(deadline_seconds=5.0)
    one = np.ones(1)
    cost = QuadraticCost(np.eye(1), 0.1 * np.eye(1), np.eye(1))
    states = [0.0]
    inputs: list[float] = []
    versions: list[str] = []
    updates: list[UpdateResult] = []
    failure = None
    for k, noise in enumerate(disturbances):
        version, dynamics = learner.snapshot()
        versions.append(version)
        x = np.array([states[-1]])
        problem = HorizonProblem(
            model=dynamics,
            model_version=version,
            cost=cost,
            x0=x,
            t0=float(k),
            previous=np.array([inputs[-1] if inputs else 0.0]),
            x_ref=np.zeros((3, 1)),
            u_ref=np.zeros((2, 1)),
            state_bounds=Box(-one, one),
            input_bounds=Box(-one, one),
            change_bounds=Box(-0.6 * one, 0.6 * one),
        )
        plan = controller.solve(problem)
        action = plan.action
        if action is None:
            failure = plan.status.name
            break
        inputs.append(float(action[0]))
        states.append(
            0.8 * states[-1] + 0.5 * inputs[-1] + (0.18 if k >= 3 else 0.0) + float(noise)
        )
        if abs(states[-1]) > 1:
            failure = "state violation"
            break
        if adaptive:
            updates.append(learner.observe(k, x, action, np.array([states[-1]])))
    return Trace(np.array(states), np.array(inputs), versions, updates, failure)
