"""Finite-action MPC with a Gaussian input-gain information bonus."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import torch
from robotorchan.acquisition.active_learning import qGaussianParameterInformationGain

from ._validation import Array, check, scalar, snapshot
from .controllers import HorizonProblem, PlanResult, SolveStatus
from .dynamics import LinearDynamics
from .estimation import GaussianBelief, estimate_state


def update_gain(
    prior: GaussianBelief, applied: Array, residual: float, noise_variance: float
) -> GaussianBelief:
    """Condition a static gain vector on one realized residual = u' gain + noise."""
    d = len(prior.mean)
    check("applied", applied, d)
    static = LinearDynamics(np.eye(d), np.zeros((d, 1)), 1.0)
    return estimate_state(
        static,
        prior,
        np.empty((0, 1)),
        np.array([[scalar("residual", residual)]]),
        H=applied[None, :],
        process_covariance=np.zeros((d, d)),
        measurement_covariance=np.array([[scalar("noise_variance", noise_variance)]]),
    )


@dataclass(frozen=True, eq=False)
class InformationMPC:
    """Enumerate admissible input sequences for a scalar state with uncertain input gains.

    The model B must equal the current posterior mean row. Candidate rows are
    complete sequences (count, horizon, nu). Optimality is relative to this set.
    The returned plan reports the physical objective before the information bonus.
    """

    belief: GaussianBelief
    sequences: Array
    noise_variance: float
    weight: float
    deadline_seconds: float | None = None

    def __post_init__(self) -> None:
        check("sequences", self.sequences, None, None, len(self.belief.mean))
        if scalar("noise_variance", self.noise_variance) <= 0 or scalar("weight", self.weight) < 0:
            raise ValueError("positive noise variance and nonnegative weight required")
        if self.deadline_seconds is not None and scalar("deadline", self.deadline_seconds) <= 0:
            raise ValueError("positive deadline required")
        if np.linalg.eigvalsh(self.belief.covariance)[0] <= 0:
            raise ValueError("positive definite gain covariance required")
        object.__setattr__(self, "sequences", snapshot(self.sequences))

    def information(self) -> Array:
        """Return half first-step plus half full-horizon joint information, in nats."""
        U = torch.tensor(self.sequences, device="cpu")
        criterion = qGaussianParameterInformationGain(
            torch.tensor(self.belief.covariance, device="cpu"),
            lambda u: u,
            lambda u: self.noise_variance * torch.eye(u.shape[-2], dtype=u.dtype, device=u.device),
        )
        gains = (criterion(U[:, :1]) + criterion(U)) * 0.5
        return check("information", gains.numpy(), len(U))

    def solve(self, problem: HorizonProblem) -> PlanResult:
        """Return only a fully searched and independently feasible proposal."""
        start = perf_counter()
        m = problem.model
        if (
            not isinstance(m, LinearDynamics)
            or m.nx != 1
            or not np.array_equal(m.B, self.belief.mean[None, :])
            or self.sequences.shape[1:] != problem.u_ref.shape
        ):
            raise ValueError("expected matching scalar linear model, gain mean and horizon")
        if problem.tube is not None:
            raise ValueError("gain uncertainty is not an additive disturbance tube")
        count = 0

        def failed(status: SolveStatus) -> PlanResult:
            return PlanResult(
                problem, status, atol=1e-6, iterations=count, solve_seconds=perf_counter() - start
            )

        def check_time() -> None:
            if self.deadline_seconds is not None and perf_counter() - start > self.deadline_seconds:
                raise TimeoutError

        best = None
        minimum = np.inf
        try:
            with np.errstate(over="raise", invalid="raise"):
                check_time()
                gains = self.information()
                for i, gain in enumerate(gains):
                    U = self.sequences[i, :, :]
                    check_time()
                    count += 1
                    X = m.rollout(problem.x0, U, W=problem.W, t0=problem.t0)
                    slack = None
                    if problem.soft_state_bounds is not None:
                        slack = np.maximum(problem.soft_state_bounds.residual(X), 0.0)
                    trial = PlanResult(
                        problem, SolveStatus.UNKNOWN, X=X, U=U, slack=slack, atol=1e-6
                    )
                    if trial.feasible and trial.objective is not None:
                        score = scalar(
                            "augmented cost", trial.objective - self.weight * float(gain)
                        )
                        if score < minimum:
                            best, minimum = trial, score
                check_time()
                if best is None:
                    return failed(SolveStatus.INFEASIBLE)
                plan = replace(
                    best,
                    status=SolveStatus.OPTIMAL,
                    iterations=count,
                    solve_seconds=perf_counter() - start,
                )
                check_time()
                return plan
        except TimeoutError:
            return failed(SolveStatus.TIMEOUT)
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
            return failed(SolveStatus.NUMERICAL_FAILURE)
