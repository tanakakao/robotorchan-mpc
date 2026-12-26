"""Constrained single shooting with exact discrete sensitivities and SciPy SLSQP."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, minimize

from ._validation import Array, check, scalar
from .controllers import HorizonProblem, PlanResult, SolveStatus
from .costs import input_changes
from .dynamics import LinearDynamics


def _evaluate(p: HorizonProblem, z: Array) -> tuple[float, Array, Array, Array]:
    """Return value, gradient, nonnegative margins and their Jacobian."""
    U = z.reshape(p.u_ref.shape)
    m, c = p.model, p.cost
    X = m.rollout(p.x0, U, W=p.W, t0=p.t0)
    # D[k] = dX[k]/dz, z stacks the inputs in chronological order.
    D = np.zeros((*X.shape, z.size))
    for k in range(len(U)):
        if isinstance(m, LinearDynamics):
            A, B = m.A, m.B
        else:
            w = None if p.W is None else p.W[k]
            A, B = m.linearize(X[k], U[k], w=w, t=p.t0 + k * m.dt)
        D[k + 1] = A @ D[k]
        D[k + 1, :, k * m.nu : (k + 1) * m.nu] += B

    value = c.evaluate(X, U, x_ref=p.x_ref, u_ref=p.u_ref, previous=p.previous)
    error = X - p.x_ref
    dx = error @ c.Q
    dx[-1] = error[-1] @ c.P
    if p.soft_state_bounds is not None and p.slack_weights is not None:
        box = p.soft_state_bounds
        distance = X - np.clip(X, box.lower, box.upper)
        value += np.sum(p.slack_weights * distance**2)
        dx += distance * p.slack_weights
    du = (U - p.u_ref) @ c.R
    changes = input_changes(U, p.previous)
    if c.S is not None:
        weighted = changes @ c.S
        du += weighted
        du[:-1] -= weighted[1:]
    if c.state_prices is not None:
        dx += 0.5 * c.state_prices
    if c.input_prices is not None:
        du += 0.5 * c.input_prices
    gradient = 2 * (du.ravel() + dx.ravel() @ D.reshape(-1, z.size))

    # x0 is fixed and checked before optimization. SLSQP expects margins >= 0.
    xmin, xmax = p.state_limits()
    g = [X[1:] - xmin[1:], xmax[1:] - X[1:]]
    J = D[1:].reshape(-1, z.size)
    rows = [J, -J]
    if p.change_bounds is not None:
        g.extend([changes - p.change_bounds.lower, p.change_bounds.upper - changes])
        diff = np.eye(z.size) - np.eye(z.size, k=-m.nu)
        rows.extend([diff, -diff])
    margins = np.concatenate([term.ravel() for term in g])
    jac = np.vstack(rows)
    return (
        scalar("objective", value),
        check("gradient", gradient, z.size),
        check("margins", margins, None),
        check("jacobian", jac, len(margins), z.size),
    )


@dataclass(frozen=True)
class NonlinearMPC:
    """Local constrained reference solver. No implicit actuation or global guarantee."""

    atol: float = 1e-6
    max_iter: int = 200
    deadline_seconds: float | None = None

    def __post_init__(self) -> None:
        if scalar("atol", self.atol) < 0:
            raise ValueError("atol must be nonnegative")
        if type(self.max_iter) is not int or not 1 <= self.max_iter <= 2**31 - 1:
            raise ValueError("max_iter must be a positive 32-bit integer")
        if self.deadline_seconds is not None and scalar("deadline", self.deadline_seconds) <= 0:
            raise ValueError("deadline_seconds must be positive")

    def solve(self, problem: HorizonProblem, *, initial_inputs: Array | None = None) -> PlanResult:
        """Minimize from an explicit input guess or the input reference, clipped to bounds."""
        start = perf_counter()
        p = problem
        if p.tube is not None:
            raise ValueError("use LinearMPC for feedback tubes")
        guess = (
            p.u_ref
            if initial_inputs is None
            else check("initial_inputs", initial_inputs, *p.u_ref.shape)
        )
        iterations = None

        def failed(status: SolveStatus) -> PlanResult:
            return PlanResult(
                p,
                status,
                atol=self.atol,
                iterations=iterations,
                solve_seconds=perf_counter() - start,
            )

        def check_time() -> None:
            if self.deadline_seconds is not None and perf_counter() - start > self.deadline_seconds:
                raise TimeoutError

        cached: tuple[Array, tuple[float, Array, Array, Array]] | None = None

        def evaluate(z: Array) -> tuple[float, Array, Array, Array]:
            nonlocal cached
            check_time()
            if cached is None or not np.array_equal(cached[0], z):
                cached = z.copy(), _evaluate(p, z)
            return cached[1]

        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if np.any(p.state_bounds.residual(p.x0[None, :]) > self.atol):
                    return failed(SolveStatus.INFEASIBLE)
                lo = np.tile(p.input_bounds.lower, len(guess))
                hi = np.tile(p.input_bounds.upper, len(guess))
                # Represent pinned terminal components once as equalities. Opposing
                # active inequalities give SLSQP linearly dependent gradients.
                terminal = p.terminal_bounds
                eq = np.empty(0, dtype=int)
                if terminal is not None:
                    eq = (len(guess) - 1) * p.model.nx + np.flatnonzero(
                        terminal.lower == terminal.upper
                    )
                constraints = []
                block = len(guess) * p.model.nx
                count = 2 * block + (2 * guess.size if p.change_bounds is not None else 0)
                keep = np.ones(count, dtype=bool)
                if eq.size > guess.size:
                    # SLSQP cannot handle more equality rows than decision variables.
                    return failed(SolveStatus.UNKNOWN)
                if eq.size:
                    keep[eq] = keep[eq + block] = False
                    constraints.append(
                        {
                            "type": "eq",
                            "fun": lambda z: evaluate(z)[2][eq],
                            "jac": lambda z: evaluate(z)[3][eq],
                        }
                    )
                if np.any(keep):
                    constraints.append(
                        {
                            "type": "ineq",
                            "fun": lambda z: evaluate(z)[2][keep],
                            "jac": lambda z: evaluate(z)[3][keep],
                        }
                    )
                result = minimize(
                    lambda z: evaluate(z)[0],
                    np.clip(guess.ravel(), lo, hi),
                    method="SLSQP",
                    jac=lambda z: evaluate(z)[1],
                    bounds=Bounds(lo, hi),
                    constraints=constraints,
                    options={"maxiter": self.max_iter, "ftol": 1e-13 if eq.size else 1e-10},
                )
                iterations = int(getattr(result, "nit", 0))
                check_time()
                if not result.success:
                    # A failed local search is not an infeasibility certificate.
                    return failed(SolveStatus.UNKNOWN)
                scalar("solver objective", result.fun)
                U = result.x.reshape(p.u_ref.shape)
                X = p.model.rollout(p.x0, U, W=p.W, t0=p.t0)
                slack = None
                if p.soft_state_bounds is not None:
                    slack = np.maximum(p.soft_state_bounds.residual(X), 0)
                plan = PlanResult(
                    p,
                    SolveStatus.OPTIMAL,
                    atol=self.atol,
                    X=X,
                    U=U,
                    slack=slack,
                    iterations=iterations,
                    solve_seconds=perf_counter() - start,
                )
                check_time()
                return plan
        except TimeoutError:
            return failed(SolveStatus.TIMEOUT)
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
            return failed(SolveStatus.NUMERICAL_FAILURE)
