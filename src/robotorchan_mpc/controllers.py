"""Controller boundary and independent plan checks. No optimizer is invoked here."""

from dataclasses import KW_ONLY, dataclass, field
from enum import Enum
from typing import Protocol

import numpy as np

from ._validation import Array, check, scalar, snapshot
from .constraints import Box
from .costs import QuadraticCost, input_changes
from .dynamics import LinearDynamics, NonlinearDynamics
from .uncertainty import FeedbackTube, Margins


class SolveStatus(Enum):
    """Backend termination classification, separate from physical feasibility."""

    OPTIMAL = "optimal"
    FEASIBLE_SUBOPTIMAL = "feasible_suboptimal"
    INFEASIBLE = "infeasible"
    TIMEOUT = "timeout"
    NUMERICAL_FAILURE = "numerical_failure"
    INVALID_INPUT = "invalid_input"
    UNKNOWN = "unknown"


@dataclass(frozen=True, kw_only=True, eq=False)
class HorizonProblem:
    """Snapshot of a single prediction problem. The horizon is the length of u_ref."""

    model: LinearDynamics | NonlinearDynamics
    model_version: str
    cost: QuadraticCost
    x0: Array
    x_ref: Array
    u_ref: Array
    previous: Array
    state_bounds: Box
    input_bounds: Box
    change_bounds: Box | None = None
    terminal_bounds: Box | None = None
    W: Array | None = None
    t0: float = 0.0
    soft_state_bounds: Box | None = None
    slack_weights: Array | None = None
    tube: FeedbackTube | None = None
    margins: Margins | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise ValueError("model_version must identify the model snapshot")
        scalar("t0", self.t0)
        nx, nu = self.model.nx, self.model.nu
        check("x0", self.x0, nx)
        check("previous", self.previous, nu)
        check("u_ref", self.u_ref, None, nu)
        check("x_ref", self.x_ref, len(self.u_ref) + 1, nx)
        self.cost.check_horizon(len(self.u_ref))
        self.model.check_disturbances(self.W, len(self.u_ref))
        if self.tube is not None:
            if not isinstance(self.model, LinearDynamics):
                raise TypeError("tube requires a linear model")
            margins = self.tube.margins(
                self.model, len(self.u_ref), rate_limits=self.change_bounds is not None
            )
            object.__setattr__(self, "margins", margins)
        if self.cost.Q.shape[0] != nx or self.cost.R.shape[0] != nu:
            raise ValueError("cost dimensions disagree with model")
        if len(self.state_bounds.lower) != nx or len(self.input_bounds.lower) != nu:
            raise ValueError("bound dimensions disagree with model")
        if self.change_bounds is not None and len(self.change_bounds.lower) != nu:
            raise ValueError("input change bounds disagree with model")
        if self.terminal_bounds is not None:
            terminal = self.terminal_bounds
            if (
                len(terminal.lower) != nx
                or np.any(terminal.lower < self.state_bounds.lower)
                or np.any(terminal.upper > self.state_bounds.upper)
            ):
                raise ValueError("terminal bounds must lie inside the hard state box")
        if self.soft_state_bounds is not None:
            box = self.soft_state_bounds
            if (
                len(box.lower) != nx
                or np.any(box.lower < self.state_bounds.lower)
                or np.any(box.upper > self.state_bounds.upper)
            ):
                raise ValueError("soft bounds must lie inside the hard state box")
            weights = check("slack_weights", self.slack_weights, nx)
            if np.any(weights <= 0):
                raise ValueError("slack weights must be positive")
        elif self.slack_weights is not None:
            raise ValueError("slack weights need soft state bounds")
        for name in ("x0", "x_ref", "u_ref", "previous", "W", "slack_weights"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, snapshot(value))

    def state_limits(self) -> tuple[Array, Array]:
        """Return physical lower and upper limits including any final inventory requirement."""
        lower = np.tile(self.state_bounds.lower, (len(self.x_ref), 1))
        upper = np.tile(self.state_bounds.upper, (len(self.x_ref), 1))
        if self.terminal_bounds is not None:
            lower[-1] = self.terminal_bounds.lower
            upper[-1] = self.terminal_bounds.upper
        return lower, upper


@dataclass(frozen=True, eq=False)
class PlanResult:
    """Check a solver candidate independently, preserving the reported termination.

    For no candidate omit both X and U. Malformed candidates raise ValueError.
    Only an optimal, independently feasible plan can expose a proposed action.
    """

    problem: HorizonProblem
    status: SolveStatus
    _: KW_ONLY
    atol: float
    X: Array | None = None
    U: Array | None = None
    slack: Array | None = None
    soft_residual: Array | None = field(init=False, default=None)
    slack_cost: float | None = field(init=False, default=None)
    iterations: int | None = None
    solve_seconds: float | None = None
    objective: float | None = field(init=False, default=None)
    dynamics_residual: Array | None = field(init=False, default=None)
    state_residual: Array | None = field(init=False, default=None)
    input_residual: Array | None = field(init=False, default=None)
    change_residual: Array | None = field(init=False, default=None)
    feasible: bool | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if not isinstance(self.status, SolveStatus):
            raise ValueError("expected a SolveStatus")
        if scalar("atol", self.atol) < 0:
            raise ValueError("atol must be nonnegative")
        if self.iterations is not None and (
            type(self.iterations) is not int or self.iterations < 0
        ):
            raise ValueError("iterations must be a nonnegative integer")
        if self.solve_seconds is not None and scalar("solve_seconds", self.solve_seconds) < 0:
            raise ValueError("solve_seconds must be nonnegative")
        if self.X is None and self.U is None and self.slack is None:
            if self.status in (SolveStatus.OPTIMAL, SolveStatus.FEASIBLE_SUBOPTIMAL):
                raise ValueError("successful termination requires a candidate")
            return

        p = self.problem
        X = snapshot(check("X", self.X, *p.x_ref.shape))
        U = snapshot(check("U", self.U, *p.u_ref.shape))
        objective = p.cost.evaluate(X, U, x_ref=p.x_ref, u_ref=p.u_ref, previous=p.previous)
        # Check each equality at the submitted states, including the initial condition.
        h = np.empty_like(X)
        with np.errstate(over="raise", invalid="raise"):
            h[0] = X[0] - p.x0
            for k in range(len(U)):
                w = None if p.W is None else p.W[k]
                h[k + 1] = X[k + 1] - p.model.step(X[k], U[k], w=w, t=p.t0 + k * p.model.dt)
        gx = p.state_bounds.residual(X)
        if p.terminal_bounds is not None:
            gx[-1] = p.terminal_bounds.residual(X[-1:])[0]
        gu = p.input_bounds.residual(U)
        if p.margins is not None:
            gx += p.margins.state
            gu += p.margins.control
        violation = max(np.max(abs(h)), np.max(gx), np.max(gu))
        if p.soft_state_bounds is not None and p.slack_weights is not None:
            slack = snapshot(check("slack", self.slack, *X.shape))
            residual = p.soft_state_bounds.residual(X)
            with np.errstate(over="raise", invalid="raise"):
                penalty = scalar("slack cost", np.sum(p.slack_weights * slack**2))
                objective = scalar("objective", objective + penalty)
                violation = max(violation, np.max(-slack), np.max(residual - slack))
            object.__setattr__(self, "slack", slack)
            object.__setattr__(self, "soft_residual", snapshot(residual))
            object.__setattr__(self, "slack_cost", penalty)
        elif self.slack is not None:
            raise ValueError("unexpected slack for a hard problem")
        if p.change_bounds is not None:
            gd = p.change_bounds.residual(input_changes(U, p.previous))
            if p.margins is not None and p.margins.change is not None:
                gd += p.margins.change
            violation = max(violation, np.max(gd))
            object.__setattr__(self, "change_residual", snapshot(gd))
        object.__setattr__(self, "X", X)
        object.__setattr__(self, "U", U)
        object.__setattr__(self, "objective", objective)
        object.__setattr__(self, "dynamics_residual", snapshot(h))
        object.__setattr__(self, "state_residual", snapshot(gx))
        object.__setattr__(self, "input_residual", snapshot(gu))
        object.__setattr__(self, "feasible", bool(violation <= self.atol))

    @property
    def action(self) -> Array | None:
        """Proposed first input only. Never applies the input to a plant."""
        if self.status is SolveStatus.OPTIMAL and self.feasible and self.U is not None:
            return self.U[0].copy()
        return None


class Controller(Protocol):
    """Solve against an estimate and a fixed model snapshot, without plant access."""

    def solve(self, problem: HorizonProblem) -> PlanResult:
        """Return an independently checked proposal for the given problem."""
        ...
