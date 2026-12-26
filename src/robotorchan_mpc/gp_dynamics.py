"""Optional differentiable GP prediction and a CPU float64 SciPy boundary."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import torch
from botorch.models.approximate_gp import ApproximateGPyTorchModel
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal, MultivariateNormal
from torch import Tensor

from ._validation import Array, scalar
from .constraints import Box
from .dynamics import NonlinearDynamics


def _check(name: str, x: Tensor, *shape: int) -> Tensor:
    if (
        not isinstance(x, Tensor)
        or x.shape != shape
        or x.dtype != torch.float64
        or x.device.type != "cpu"
        or not torch.isfinite(x).all()
    ):
        raise ValueError(f"{name} must be finite CPU float64 with shape {shape}")
    return x


def _covariance(matrix: Tensor, size: int) -> Tensor:
    _check("covariance", matrix, size, size)
    tol = 100 * size * torch.finfo(matrix.dtype).eps * max(1.0, matrix.detach().abs().max().item())
    if not torch.allclose(matrix, matrix.T, rtol=0, atol=tol):
        raise ValueError("asymmetric posterior covariance")
    matrix = (matrix + matrix.T) * 0.5
    if torch.linalg.eigvalsh(matrix.detach())[0] < -tol:
        raise ValueError("indefinite posterior covariance")
    return matrix


@dataclass(frozen=True)
class LinearizedPrediction:
    """Nominal states, state covariance blocks and flattened time-major covariance."""

    mean: Tensor
    marginal: Tensor
    joint: Tensor


@dataclass(frozen=True, eq=False)
class GPDynamics:
    """Autonomous latent transition on [state, control] with outputs in state order."""

    model: Model
    nx: int
    nu: int
    dt: float
    target: Literal["next", "delta", "residual"]
    domain: Box
    nominal: Callable[[Tensor, Tensor, float], Tensor] | None = None
    output_map: Tensor | None = None
    _primed: bool = field(init=False, default=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.nx) is not int or type(self.nu) is not int or min(self.nx, self.nu) < 1:
            raise ValueError("positive integer state and input dimensions required")
        if scalar("dt", self.dt) <= 0 or self.target not in ("next", "delta", "residual"):
            raise ValueError("expected positive dt and next, delta or residual target")
        if len(self.domain.lower) != self.nx + self.nu:
            raise ValueError("feature bounds disagree with dimensions")
        if self.target == "residual":
            if not callable(self.nominal):
                raise ValueError("residual targets require a nominal next-state map")
        elif self.nominal is not None:
            raise ValueError("nominal map only applies to residual targets")
        if self.output_map is None:
            if self.model.num_outputs != self.nx:
                raise ValueError("provide output_map for reduced outputs")
        else:
            matrix = _check("output_map", self.output_map, self.nx, self.model.num_outputs)
            if matrix.requires_grad:
                raise ValueError("output_map must be fixed")
            object.__setattr__(self, "output_map", matrix.clone())
        for parameter in self.model.parameters():
            if parameter.dtype != torch.float64 or parameter.device.type != "cpu":
                raise ValueError("expected CPU float64 model parameters")
        self._require_eval()

    def _require_eval(self) -> None:
        if self.model.training:
            raise ValueError("supply a fitted model in evaluation mode")

    def _features(self, x: Tensor, u: Tensor) -> Tensor:
        z = torch.cat((_check("x", x, self.nx), _check("u", u, self.nu)))
        if (z < torch.tensor(self.domain.lower)).any() or (
            z > torch.tensor(self.domain.upper)
        ).any():
            raise ValueError("GP query outside declared feature domain")
        return z

    def _posterior(self, features: Tensor) -> GPyTorchPosterior:
        # Variational prediction may cache an inducing factor computed from the
        # first query. Keep that cache independent of any rollout's autograd graph.
        if isinstance(self.model, ApproximateGPyTorchModel) and not self._primed:
            with torch.no_grad():
                self.model.posterior(features.detach(), observation_noise=False)
            object.__setattr__(self, "_primed", True)
        posterior = self.model.posterior(features, observation_noise=False)
        if not isinstance(posterior, GPyTorchPosterior):
            raise TypeError("expected a Gaussian GPyTorch posterior")
        return posterior

    def step(self, x: Tensor, u: Tensor) -> Tensor:
        """Compose the mapped GP mean with the declared deterministic baseline."""
        self._require_eval()
        features = self._features(x, u)
        posterior = self._posterior(features[None, :])
        mean = _check("mean", posterior.mean, 1, self.model.num_outputs)[0]
        if self.output_map is not None:
            mean = self.output_map @ mean
        if self.nominal is not None:
            base = _check("nominal", self.nominal(x, u, self.dt), self.nx)
            mean = base + mean
        elif self.target == "delta":
            mean = x + mean
        return _check("next state", mean, self.nx)

    def rollout(self, x0: Tensor, U: Tensor) -> Tensor:
        """Compose posterior means without propagating a distribution."""
        if U.ndim != 2 or len(U) == 0:
            raise ValueError("expected a nonempty input sequence")
        _check("U", U, len(U), self.nu)
        states = [x0]
        for u in U:
            states.append(self.step(states[-1], u))
        return torch.stack(states)

    def linearized_rollout(self, x0: Tensor, U: Tensor) -> LinearizedPrediction:
        """First-order GP uncertainty along the nominal path, conditional on exact x0."""
        X = self.rollout(x0, U)
        n, d, r = len(U), self.nx, self.model.num_outputs
        features = torch.cat((X[:-1], U), dim=1)
        distribution = self._posterior(features).distribution
        if isinstance(distribution, MultitaskMultivariateNormal):
            # Paired indexing handles both task-major and interleaved GPyTorch layouts.
            times = torch.arange(n).repeat_interleave(r)
            outputs = torch.arange(r).repeat(n)
            distribution = distribution[times, outputs]
        if not isinstance(distribution, MultivariateNormal):
            raise TypeError("a Gaussian posterior is required")
        K = _covariance(distribution.covariance_matrix, n * r)
        # Map one jointly distributed latent residual vector to state perturbations.
        injection = (
            torch.eye(n * d, dtype=X.dtype, device=X.device)
            if self.output_map is None
            else torch.kron(torch.eye(n, dtype=X.dtype, device=X.device), self.output_map)
        )
        rows = [X.new_zeros((d, n * r))]
        for k in range(n):
            A = torch.autograd.functional.jacobian(
                lambda x, u=U[k]: self.step(x, u), X[k], create_graph=torch.is_grad_enabled()
            )
            rows.append(A @ rows[-1] + injection[k * d : (k + 1) * d])
        L = torch.cat(rows)
        joint = _covariance(L @ K @ L.T, (n + 1) * d)
        marginal = torch.stack([joint[i : i + d, i : i + d] for i in range(0, len(joint), d)])
        return LinearizedPrediction(X, marginal, joint)

    def as_nonlinear(self) -> NonlinearDynamics:
        """Expose only the mean map and its exact input derivatives to SciPy."""

        def transition(x: Array, u: Array, w: Array | None, t: float, dt: float) -> Array:
            return self.step(torch.tensor(x), torch.tensor(u)).detach().numpy()

        def jacobian(
            x: Array, u: Array, w: Array | None, t: float, dt: float
        ) -> tuple[Array, Array]:
            A, B = torch.autograd.functional.jacobian(self.step, (torch.tensor(x), torch.tensor(u)))
            return A.detach().numpy(), B.detach().numpy()

        return NonlinearDynamics(self.nx, self.nu, self.dt, transition, jacobian)
