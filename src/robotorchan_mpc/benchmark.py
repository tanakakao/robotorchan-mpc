"""Seed-paired simulation benchmark. Requires the qp extra."""

import json
import os
import platform
from collections import Counter
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from time import perf_counter

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.stats import t

from . import Box, HorizonProblem, LinearDynamics, QuadraticCost
from ._validation import Array, scalar
from .linear_mpc import LinearMPC
from .nonlinear_mpc import NonlinearMPC

_PLANTS = {"integrator": (0.0, 0.0), "spring": (-2.0, -0.4), "upright": (1.0, -0.1)}
_Q = np.diag([4.0, 1.0])
_R = np.array([[0.2]])
_LIMIT = np.array([1.0, 2.0])
_DT = 0.2


@dataclass
class _Trial:
    seconds: list[float] = field(default_factory=list)
    failure: str | None = None
    excess: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)


def _episode(
    model: LinearDynamics,
    problem: HorizonProblem,
    gain: Array,
    controller: LinearMPC | NonlinearMPC | None,
    errors: Array,
    deadline: float,
) -> _Trial:
    trial = _Trial()
    x, previous = problem.x0, problem.previous
    loss = effort = moves = 0.0
    positions = []
    for k, error in enumerate(errors):
        p = replace(problem, x0=x, previous=previous, t0=k * _DT)
        start = perf_counter()
        if controller is None:
            u = np.clip(previous + np.clip(-gain @ x - previous, -0.6, 0.6), -2.0, 2.0)
        else:
            plan = controller.solve(p)
            u = plan.action
            if u is None:
                trial.failure = plan.status.name if plan.feasible is None else "REJECTED"
        elapsed = perf_counter() - start
        trial.seconds.append(elapsed)
        if elapsed > deadline:
            trial.failure = "TIMEOUT"
        if trial.failure or u is None:
            return trial
        du = float(u[0] - previous[0])
        if not np.isfinite(u).all():
            trial.failure = "NONFINITE"
            return trial
        trial.excess = max(trial.excess, abs(float(u[0])) - 2.0, abs(du) - 0.6)
        if trial.excess > 1e-6:
            trial.failure = "INPUT_OR_RATE"
            return trial
        loss += float(x @ _Q @ x + u @ _R @ u)
        effort += float(u @ u)
        moves += du**2
        x = model.step(x, u) + error
        if not np.isfinite(x).all():
            trial.failure = "NONFINITE"
            return trial
        trial.excess = max(trial.excess, float(np.max(abs(x) - _LIMIT)))
        if trial.excess > 1e-6:
            trial.failure = "STATE"
            return trial
        previous = u
        positions.append(x[0])
    e = np.asarray(positions)
    outside = np.flatnonzero(abs(e) > 0.05)
    trial.metrics = dict(
        cost=loss + float(x @ problem.cost.P @ x),
        rmse=float(np.sqrt(np.mean(e**2))),
        iae=float(abs(e).sum() * _DT),
        ise=float(e @ e * _DT),
        itae=float(abs(e) @ np.arange(1, len(e) + 1) * _DT**2),
        effort=effort,
        moves=moves,
        overshoot=max(0.0, float(np.max(-np.sign(problem.x0[0]) * e))),
        last_outside_seconds=float(outside[-1] + 1 if len(outside) else 0) * _DT,
    )
    return trial


def _interval(values: list[float]) -> list[float]:
    mean = float(np.mean(values))
    radius = float(t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values)))
    return [mean, mean - radius, mean + radius]


def _summary(trials: list[_Trial], baseline: list[_Trial]) -> dict[str, object]:
    times = [dt for trial in trials for dt in trial.seconds]
    report: dict[str, object] = {
        "attempts": len(times),
        "seconds_p50_p95_p99": np.quantile(times, [0.5, 0.95, 0.99]).tolist(),
        "failures": dict(Counter(r.failure for r in trials if r.failure)),
        "max_excess": max(r.excess for r in trials),
    }
    if all(r.metrics for r in trials):
        report["mean_ci95"] = {
            key: _interval([r.metrics[key] for r in trials]) for key in trials[0].metrics
        }
        if all(r.metrics for r in baseline):
            report["cost_minus_osqp_ci95"] = _interval(
                [
                    r.metrics["cost"] - b.metrics["cost"]
                    for r, b in zip(trials, baseline, strict=True)
                ]
            )
    return report


def benchmark(*, episodes: int = 16, deadline_seconds: float = 2.0) -> dict[str, object]:
    """Compare cold decisions on matched ten-step paths, suppressing incomplete scores."""
    if type(episodes) is not int or episodes < 2:
        raise ValueError("episodes must be an integer >= 2")
    deadline_seconds = scalar("deadline_seconds", deadline_seconds)
    seeds = list(range(15100, 15100 + episodes))
    results = _panel(seeds, deadline_seconds)
    return {
        "seeds": seeds,
        "deadline_seconds": deadline_seconds,
        "results": results,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {key: version(key) for key in ("numpy", "scipy", "osqp", "robotorchan-mpc")},
        "threads": {key: os.getenv(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
    }


def _panel(seeds: list[int], deadline_seconds: float) -> dict[str, dict[str, dict[str, object]]]:
    methods = {
        "osqp": LinearMPC(deadline_seconds=deadline_seconds),
        "slsqp": NonlinearMPC(deadline_seconds=deadline_seconds),
        "lqr": None,
    }
    results = {}
    for name, row in _PLANTS.items():
        model = LinearDynamics.from_continuous(
            np.array([[0.0, 1.0], row]), np.array([[0.0], [1.0]]), _DT
        )
        a, b = model.A, model.B
        terminal = solve_discrete_are(a, b, _Q, _R)
        gain = np.linalg.solve(_R + b.T @ terminal @ b, b.T @ terminal @ a)
        trials: dict[str, list[_Trial]] = {key: [] for key in methods}
        for seed in seeds:
            rng = np.random.default_rng(seed)
            problem = HorizonProblem(
                model=model,
                model_version=name,
                x0=rng.uniform(-0.45, 0.45, 2),
                previous=np.zeros(1),
                cost=QuadraticCost(_Q, _R, terminal),
                x_ref=np.zeros((7, 2)),
                u_ref=np.zeros((6, 1)),
                state_bounds=Box(-_LIMIT, _LIMIT),
                input_bounds=Box(np.array([-2.0]), np.array([2.0])),
                change_bounds=Box(np.array([-0.6]), np.array([0.6])),
            )
            errors = rng.normal(0.0, 0.01, (10, 2))
            for key, controller in methods.items():
                trials[key].append(
                    _episode(model, problem, gain, controller, errors, deadline_seconds)
                )
        results[name] = {key: _summary(rows, trials["osqp"]) for key, rows in trials.items()}
    return results


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
