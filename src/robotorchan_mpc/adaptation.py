"""Single-writer, copy-on-update adaptation for scalar linear plants with GP residuals."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from robotorchan.models.temporal import StreamingVariationalGP
from robotorchan.temporal import CUSUMState, predictive_residuals

from ._validation import Array, check, scalar
from .constraints import Box
from .dynamics import LinearDynamics, NonlinearDynamics
from .gp_dynamics import GPDynamics


@dataclass(frozen=True)
class UpdateResult:
    """Publication outcome and standardized innovation before assimilation."""

    status: Literal["updated", "forgot", "outlier", "timeout", "numerical_failure"]
    version: str
    elapsed_seconds: float
    innovation: float | None


class AdaptiveResidual:
    """Publish validated streaming GP snapshots between solves, in sample order."""

    def __init__(
        self,
        baseline: LinearDynamics,
        model: StreamingVariationalGP,
        domain: Box,
        *,
        name: str,
        budget_seconds: float,
        drift_threshold: float = 3.0,
        outlier_threshold: float = 10.0,
        forgetting: float = 0.1,
    ) -> None:
        if baseline.nx != 1 or baseline.E is not None:
            raise ValueError("expected scalar baseline without disturbance channels")
        if not isinstance(model, StreamingVariationalGP) or model.training:
            raise ValueError("expected an evaluated streaming GP")
        z = model.inducing_points
        if (
            not isinstance(z, torch.Tensor)
            or z.device.type != "cpu"
            or z.dtype != torch.float64
            or z.shape[1] != 1 + baseline.nu
            or len(domain.lower) != z.shape[1]
        ):
            raise ValueError("expected CPU float64 features [state, applied input]")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must identify the model lineage")
        self._budget = scalar("budget_seconds", budget_seconds)
        self._drift = scalar("drift_threshold", drift_threshold)
        self._outlier = scalar("outlier_threshold", outlier_threshold)
        self._forgetting = scalar("forgetting", forgetting)
        if min(self._budget, self._drift, self._outlier) <= 0 or not 0 <= self._forgetting < 1:
            raise ValueError("positive budget and thresholds and forgetting in [0,1) required")
        self._name = name
        self._baseline = baseline
        self._domain = domain
        self._model = deepcopy(model)
        self._revision = 0
        self._last = -1
        self._state = CUSUMState()

    @property
    def version(self) -> str:
        return f"{self._name}/{self._revision}"

    def snapshot(self) -> tuple[str, NonlinearDynamics]:
        """Bind the current version and mean transition for a new HorizonProblem."""
        A = torch.tensor(self._baseline.A)
        B = torch.tensor(self._baseline.B)
        gp = GPDynamics(
            self._model,
            1,
            self._baseline.nu,
            self._baseline.dt,
            "residual",
            self._domain,
            nominal=lambda x, u, dt: A @ x + B @ u,
        )
        return self.version, gp.as_nonlinear()

    @torch.no_grad()
    def observe(self, step: int, x: Array, applied: Array, next_x: Array) -> UpdateResult:
        """Consume one completed transition once. Rejected samples also advance the cursor."""
        start = perf_counter()
        if type(step) is not int or step <= self._last:
            raise ValueError("expected increasing nonnegative transition indices")
        predicted = self._baseline.step(x, applied)
        check("next_x", next_x, 1)
        features = np.concatenate((x, applied))
        if np.any(features < self._domain.lower) or np.any(features > self._domain.upper):
            raise ValueError("transition outside feature domain")
        X = torch.tensor(features[None, :])
        Y = torch.tensor(next_x[None, :]) - torch.tensor(predicted)
        self._last = step
        innovation = None
        try:
            prior = self._model.posterior(X, observation_noise=True)
            residual, _ = predictive_residuals(Y, prior.mean, prior.variance)
            innovation = residual.item()
            if not np.isfinite(innovation):
                raise FloatingPointError("invalid innovation")
            if abs(innovation) > self._outlier:
                return UpdateResult("outlier", self.version, perf_counter() - start, innovation)
            state, drift = self._state.update(innovation, threshold=self._drift)
            candidate = deepcopy(self._model)
            candidate.append_observations(X, Y, forgetting=self._forgetting if drift else 1.0)
            posterior = candidate.posterior(X)
            if (
                not torch.isfinite(posterior.mean).all()
                or not torch.isfinite(posterior.variance).all()
            ):
                raise FloatingPointError("invalid candidate moments")
        except (ValueError, RuntimeError, FloatingPointError):
            return UpdateResult(
                "numerical_failure", self.version, perf_counter() - start, innovation
            )
        elapsed = perf_counter() - start
        if elapsed > self._budget:
            return UpdateResult("timeout", self.version, elapsed, innovation)
        self._model = candidate
        self._state = CUSUMState() if drift else state
        self._revision += 1
        return UpdateResult("forgot" if drift else "updated", self.version, elapsed, innovation)
