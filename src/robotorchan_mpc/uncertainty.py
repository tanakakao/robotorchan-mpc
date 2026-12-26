"""Finite-horizon feedback tubes for additive state disturbances."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.stats import binomtest, norm

from ._validation import Array, check, scalar, snapshot
from .dynamics import LinearDynamics

if TYPE_CHECKING:
    from .controllers import PlanResult


def _psd(covariance: Array, n: int) -> Array:
    check("covariance", covariance, n, n)
    tolerance = 100 * n * np.finfo(float).eps * np.max(abs(covariance))
    if not np.allclose(covariance, covariance.T, atol=tolerance, rtol=0):
        raise ValueError("covariance must be symmetric")
    matrix = 0.5 * covariance + 0.5 * covariance.T
    if np.linalg.eigvalsh(matrix)[0] < -tolerance:
        raise ValueError("covariance must be positive semidefinite")
    return matrix


def gaussian_margin(a: Array, covariance: Array, epsilon: float) -> float:
    """One-sided Gaussian quantile offset for a linear form a @ x."""
    check("a", a, None)
    if not 0 < scalar("epsilon", epsilon) < 1:
        raise ValueError("epsilon must lie strictly between zero and one")
    with np.errstate(over="raise", invalid="raise"):
        variance = a @ _psd(covariance, len(a)) @ a
        return scalar("margin", norm.isf(epsilon) * np.sqrt(max(variance, 0.0)))


@dataclass(frozen=True, eq=False)
class Margins:
    """Symmetric inward offsets in physical units, including the initial state."""

    state: Array
    control: Array
    change: Array | None
    tail_probability: float | None


@dataclass(frozen=True, eq=False)
class FeedbackTube:
    """Error feedback u = v + gain @ (x - nominal), with exact initial state."""

    gain: Array
    kind: Literal["box", "gaussian", "scenarios"]
    data: Array
    risk: float | None = None

    def __post_init__(self) -> None:
        check("gain", self.gain, None, None)
        nx = self.gain.shape[1]
        if self.kind == "box":
            if (check("radius", self.data, nx) < 0).any():
                raise ValueError("disturbance radii must be nonnegative")
        elif self.kind == "gaussian":
            if self.risk is None or not 0 < scalar("risk", self.risk) < 1:
                raise ValueError("Gaussian trajectory risk must lie in (0,1)")
            check("covariance", self.data, None, None)
        elif self.kind == "scenarios":
            check("scenarios", self.data, None, None, nx)
        else:
            raise ValueError("unsupported uncertainty kind")
        if self.kind != "gaussian" and self.risk is not None:
            raise ValueError("risk applies only to Gaussian disturbances")
        object.__setattr__(self, "gain", snapshot(self.gain))
        object.__setattr__(self, "data", snapshot(self.data))

    def _closed_loop(self, model: LinearDynamics) -> Array:
        if not isinstance(model, LinearDynamics):
            raise TypeError("feedback tubes require linear dynamics")
        check("gain", self.gain, model.nu, model.nx)
        return model.A + model.B @ self.gain

    def invariant_box(self, model: LinearDynamics, radius: Array) -> bool:
        """Check robust positive invariance of a proposed symmetric error box."""
        if self.kind != "box" or (check("radius", radius, model.nx) < 0).any():
            raise ValueError("requires bounded disturbances and nonnegative error radii")
        return bool(np.all(abs(self._closed_loop(model)) @ radius + self.data <= radius))

    def margins(self, model: LinearDynamics, horizon: int, *, rate_limits: bool) -> Margins:
        """Propagate full disturbance responses, preserving shared disturbances in rates."""
        if type(horizon) is not int or horizon < 1:
            raise ValueError("positive integer horizon required")
        F = self._closed_loop(model)
        n, d = horizon, model.nx
        response = np.zeros((n + 1, d, n * d))
        for k in range(n):
            response[k + 1] = F @ response[k]
            response[k + 1, :, k * d : (k + 1) * d] = np.eye(d)
        control = self.gain @ response[:-1]
        maps = [response, control]
        if rate_limits:
            maps.append(np.diff(control, axis=0, prepend=np.zeros_like(control[:1])))
        rows = np.vstack([a.reshape(-1, n * d) for a in maps])
        tail = None
        if self.kind == "box":
            offsets = abs(rows) @ np.tile(self.data, n)
        elif self.kind == "scenarios":
            check("scenarios", self.data, None, n, d)
            offsets = np.max(abs(self.data.reshape(len(self.data), -1) @ rows.T), axis=0)
        else:
            covariance = _psd(self.data, n * d)
            # Split the trajectory budget across both tails of every noninitial row.
            assert self.risk is not None
            tail = self.risk / (2 * (len(rows) - d))
            if tail == 0:
                raise ValueError("per-tail risk underflow")
            variance = np.sum((rows @ covariance) * rows, axis=1)
            offsets = norm.isf(tail) * np.sqrt(np.maximum(variance, 0.0))
        check("offsets", offsets, len(rows))
        i = (n + 1) * d
        j = i + n * model.nu
        return Margins(
            snapshot(offsets[:i].reshape(n + 1, d)),
            snapshot(offsets[i:j].reshape(n, model.nu)),
            snapshot(offsets[j:].reshape(n, model.nu)) if rate_limits else None,
            tail,
        )


@dataclass(frozen=True)
class ViolationReport:
    """Count independent trajectories with any hard violation and exact binomial interval."""

    violations: int
    total: int
    rate: float
    interval: tuple[float, float]


def evaluate_scenarios(
    plan: "PlanResult", disturbances: Array, *, confidence: float = 0.95
) -> ViolationReport:
    """Replay one accepted plan with its feedback policy on held-out paths."""
    p = plan.problem
    m = p.model
    if not isinstance(m, LinearDynamics) or plan.action is None or plan.X is None or plan.U is None:
        raise ValueError("expected an accepted linear plan")
    check("disturbances", disturbances, None, len(plan.U), m.nx)
    if not 0 < scalar("confidence", confidence) < 1:
        raise ValueError("confidence must lie in (0,1)")
    count = len(disturbances)
    state = np.tile(p.x0, (count, 1))
    previous = np.tile(p.previous, (count, 1))
    bad = np.any(p.state_bounds.residual(state) > plan.atol, axis=1)
    for k in range(len(plan.U)):
        applied = np.tile(plan.U[k], (count, 1))
        if p.tube is not None:
            applied += (state - plan.X[k]) @ p.tube.gain.T
        bad |= np.any(p.input_bounds.residual(applied) > plan.atol, axis=1)
        if p.change_bounds is not None:
            bad |= np.any(p.change_bounds.residual(applied - previous) > plan.atol, axis=1)
        state = state @ m.A.T + applied @ m.B.T + disturbances[:, k]
        if m.E is not None and p.W is not None:
            state += m.E @ p.W[k]
        bad |= np.any(p.state_bounds.residual(state) > plan.atol, axis=1)
        previous = applied
    if p.terminal_bounds is not None:
        bad |= np.any(p.terminal_bounds.residual(state) > plan.atol, axis=1)
    failures = int(bad.sum())
    ci = binomtest(failures, count).proportion_ci(confidence_level=confidence, method="exact")
    return ViolationReport(failures, count, failures / count, (float(ci.low), float(ci.high)))
