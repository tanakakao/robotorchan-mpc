"""Sparse full-space linear MPC. Requires the optional qp extra."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import osqp
from scipy import sparse as sp

from ._validation import Array, scalar
from .controllers import HorizonProblem, PlanResult, SolveStatus
from .dynamics import LinearDynamics


def _assemble(p: HorizonProblem) -> tuple[sp.csc_matrix, Array, sp.csc_matrix, Array, Array]:
    """Build OSQP data for time-major blocks z = (X, U[, slack])."""
    m, c = p.model, p.cost
    if not isinstance(m, LinearDynamics):
        raise TypeError("LinearMPC requires LinearDynamics")
    n, nx, nu = len(p.u_ref), m.nx, m.nu
    size_x, size_u = p.x_ref.size, p.u_ref.size
    size_s = size_x if p.soft_state_bounds is not None else 0
    identity = sp.eye(size_x + size_u + size_s, format="csr")
    X, U = identity[:size_x], identity[size_x : size_x + size_u]
    shift = sp.eye(n, k=-1)
    delta = sp.kron(sp.eye(n) - shift, sp.eye(nu)) @ U
    offset = np.zeros(size_u)
    offset[:nu] = p.previous

    Q = sp.block_diag([sp.csc_matrix(c.Q)] * n + [c.P])
    R = sp.kron(sp.eye(n), c.R)
    H = X.T @ Q @ X + U.T @ R @ U
    q = -(X.T @ (Q @ p.x_ref.ravel()) + U.T @ (R @ p.u_ref.ravel()))
    if c.S is not None:
        S = sp.kron(sp.eye(n), c.S)
        H += delta.T @ S @ delta
        q -= delta.T @ (S @ offset)

    # q is doubled below along with the quadratic Hessian.
    if c.state_prices is not None:
        q += 0.5 * (X.T @ c.state_prices.ravel())
    if c.input_prices is not None:
        q += 0.5 * (U.T @ c.input_prices.ravel())

    # Initial condition, then x[k+1] - A x[k] - B u[k] = E w[k].
    dynamics = X[nx:] - sp.kron(sp.eye(n), m.A) @ X[:-nx] - sp.kron(sp.eye(n), m.B) @ U
    forcing = np.zeros(n * nx)
    if p.W is not None and m.E is not None:
        forcing = (p.W @ m.E.T).ravel()
    rows = [X[:nx], dynamics, X, U]
    mx = 0.0 if p.margins is None else p.margins.state
    mu = 0.0 if p.margins is None else p.margins.control
    xmin, xmax = p.state_limits()
    lower = [
        p.x0,
        forcing,
        (xmin + mx).ravel(),
        (np.tile(p.input_bounds.lower, (n, 1)) + mu).ravel(),
    ]
    upper = [
        p.x0,
        forcing,
        (xmax - mx).ravel(),
        (np.tile(p.input_bounds.upper, (n, 1)) - mu).ravel(),
    ]
    if p.change_bounds is not None:
        rows.append(delta)
        md = 0.0 if p.margins is None or p.margins.change is None else p.margins.change.ravel()
        lower.append(offset + np.tile(p.change_bounds.lower, n) + md)
        upper.append(offset + np.tile(p.change_bounds.upper, n) - md)
    if p.soft_state_bounds is not None and p.slack_weights is not None:
        slack = identity[-size_s:]
        H += slack.T @ sp.diags(np.tile(p.slack_weights, n + 1)) @ slack
        rows.extend([slack, X + slack, X - slack])
        inf = np.full(size_s, np.inf)
        lower.extend([np.zeros(size_s), np.tile(p.soft_state_bounds.lower, n + 1), -inf])
        upper.extend([inf, inf, np.tile(p.soft_state_bounds.upper, n + 1)])
    # OSQP uses 1/2 z' P z + q' z. Reference-only constants are omitted.
    return (
        sp.triu(2 * H, format="csc"),
        2 * q,
        sp.vstack(rows, format="csc"),
        np.concatenate(lower),
        np.concatenate(upper),
    )


def _shift(p: HorizonProblem, previous: PlanResult) -> Array:
    """Shift an accepted input sequence, repeat its tail and reconstruct the state."""
    U = previous.U
    if (
        previous.action is None
        or U is None
        or U.shape != p.u_ref.shape
        or previous.problem.model_version != p.model_version
    ):
        raise ValueError("warm start requires an accepted plan with matching version and inputs")
    shifted = np.vstack((U[1:], U[-1:]))
    X = p.model.rollout(p.x0, shifted, W=p.W, t0=p.t0)
    blocks = [X.ravel(), shifted.ravel()]
    if p.soft_state_bounds is not None:
        blocks.append(np.maximum(p.soft_state_bounds.residual(X), 0).ravel())
    return np.concatenate(blocks)


@dataclass(frozen=True)
class LinearMPC:
    """OSQP controller with independent physical checks and an optional wall-time budget."""

    atol: float = 1e-6
    max_iter: int = 10000
    deadline_seconds: float | None = None

    def __post_init__(self) -> None:
        if scalar("atol", self.atol) < 0:
            raise ValueError("atol must be nonnegative")
        if type(self.max_iter) is not int or not 1 <= self.max_iter <= 2**31 - 1:
            raise ValueError("max_iter must be a positive 32-bit integer")
        if self.deadline_seconds is not None and scalar("deadline", self.deadline_seconds) <= 0:
            raise ValueError("deadline_seconds must be positive")

    def solve(self, problem: HorizonProblem, *, warm_start: PlanResult | None = None) -> PlanResult:
        """Solve once without applying an input or retaining any implicit warm state."""
        start = perf_counter()
        try:
            with np.errstate(over="raise", invalid="raise"):
                guess = None if warm_start is None else _shift(problem, warm_start)
                P, q, A, lower, upper = _assemble(problem)
                if np.any(lower > upper):
                    return PlanResult(
                        problem,
                        SolveStatus.INFEASIBLE,
                        atol=self.atol,
                        solve_seconds=perf_counter() - start,
                    )
                solver = osqp.OSQP()
                options = {}
                if self.deadline_seconds is not None:
                    remaining = self.deadline_seconds - (perf_counter() - start)
                    if remaining <= 0:
                        return PlanResult(
                            problem,
                            SolveStatus.TIMEOUT,
                            atol=self.atol,
                            solve_seconds=perf_counter() - start,
                        )
                    options["time_limit"] = remaining
                solver.setup(
                    P=P,
                    q=q,
                    A=A,
                    l=lower,
                    u=upper,
                    verbose=False,
                    max_iter=self.max_iter,
                    eps_abs=1e-8,
                    eps_rel=1e-8,
                    eps_prim_inf=1e-8,
                    eps_dual_inf=1e-8,
                    polishing=True,
                    **options,
                )
                if guess is not None:
                    solver.warm_start(x=guess)
                raw = solver.solve(raise_error=False)
                plan = self._validate(
                    problem, raw.x, raw.info.status, raw.info.iter, perf_counter() - start
                )
        except (osqp.OSQPException, FloatingPointError, RuntimeError):
            plan = PlanResult(
                problem,
                SolveStatus.NUMERICAL_FAILURE,
                atol=self.atol,
                solve_seconds=perf_counter() - start,
            )
        elapsed = perf_counter() - start
        if self.deadline_seconds is not None and elapsed > self.deadline_seconds:
            return PlanResult(
                problem,
                SolveStatus.TIMEOUT,
                atol=self.atol,
                iterations=plan.iterations,
                solve_seconds=elapsed,
            )
        return plan

    def _validate(
        self, p: HorizonProblem, z: Array | None, status: str, iterations: int, seconds: float
    ) -> PlanResult:
        mapped = {
            "solved": SolveStatus.OPTIMAL,
            "primal infeasible": SolveStatus.INFEASIBLE,
            "run time limit reached": SolveStatus.TIMEOUT,
            "problem non convex": SolveStatus.NUMERICAL_FAILURE,
            "dual infeasible": SolveStatus.NUMERICAL_FAILURE,
        }.get(status, SolveStatus.UNKNOWN)
        if mapped is SolveStatus.OPTIMAL:
            i = p.x_ref.size
            j = i + p.u_ref.size
            size = j if p.soft_state_bounds is None else j + i
            if z is not None and z.shape == (size,) and np.isfinite(z).all():
                return PlanResult(
                    p,
                    mapped,
                    atol=self.atol,
                    iterations=iterations,
                    solve_seconds=seconds,
                    X=z[:i].reshape(p.x_ref.shape),
                    U=z[i:j].reshape(p.u_ref.shape),
                    slack=None if size == j else z[j:].reshape(p.x_ref.shape),
                )
            mapped = SolveStatus.NUMERICAL_FAILURE
        return PlanResult(p, mapped, atol=self.atol, iterations=iterations, solve_seconds=seconds)
