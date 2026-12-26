"""Calibrated two-tank benchmark with a single measured transfer per sample."""

from dataclasses import dataclass

import numpy as np
import torch
from botorch.models.transforms.input import Normalize
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.means import ZeroMean
from robotorchan.models import SingleTaskGP
from robotorchan.physics import GaussianCalibration, fit_calibration_map
from torch import Tensor

from .constraints import Box
from .dynamics import LinearDynamics
from .gp_dynamics import GPDynamics

DT = 0.5  # seconds
NOISE_VAR = 4e-6  # litres squared
PRIOR_MEAN = 0.15  # inverse seconds
PRIOR_SD = 0.05


def transfer(features: Tensor) -> Tensor:
    """Synthetic discrete plant's signed transfer in litres for [V1, V2, pump]."""
    v1, v2, pump = features.unbind(-1)
    difference = v1 - v2
    return DT * (pump + 0.18 * difference + 0.04 * difference**3)


def training_data(seed: int = 17) -> tuple[Tensor, Tensor]:
    """Return 25 calibration points and noisy metered transfers, independent of evaluation."""
    axis = torch.linspace(-1, 1, 5, dtype=torch.float64)
    v, pump = torch.cartesian_prod(1 + 0.6 * axis, 0.3 * axis).unbind(1)
    features = torch.stack((v, 2 - v, pump), dim=1)
    noise = torch.randn(len(v), generator=torch.Generator().manual_seed(seed), dtype=v.dtype)
    return features, transfer(features) + NOISE_VAR**0.5 * noise


def _nominal_transfer(features: Tensor, theta: Tensor) -> Tensor:
    return DT * (features[:, 2] + theta[0] * (features[:, 0] - features[:, 1]))


def _kernel() -> ScaleKernel:
    """Fixed covariance for transfers in litres on normalized inputs."""
    kernel = ScaleKernel(RBFKernel()).double()
    kernel.base_kernel.lengthscale = torch.tensor(0.6, dtype=torch.double)
    kernel.outputscale = torch.tensor(0.04, dtype=torch.double)
    return kernel.requires_grad_(False)


@dataclass(frozen=True)
class TankModels:
    """All predictors use the same sample period and transfer convention."""

    rate: float
    physical: LinearDynamics
    gp: GPDynamics
    hybrid: GPDynamics
    calibration: GaussianCalibration


def fit_tanks(seed: int = 17) -> TankModels:
    """Calibrate the exchange rate and condition both GPs on the same metered data."""
    Z, y = training_data(seed)
    direction = Z.new_tensor([[-1.0], [1.0]])
    bounds = Z.new_tensor([[0.0, 0.0, -0.3], [2.0, 2.0, 0.3]])
    normalize = Normalize(d=3, bounds=bounds)
    kernel = _kernel()

    def covariance(a: Tensor, b: Tensor, theta: Tensor) -> Tensor:
        return kernel(normalize(a), normalize(b)).to_dense()

    calibration = GaussianCalibration(
        Z,
        y,
        _nominal_transfer,
        covariance,
        NOISE_VAR,
        lambda theta: -0.5 * ((theta[0] - PRIOR_MEAN) / PRIOR_SD) ** 2,
    )
    estimate = fit_calibration_map(calibration, Z.new_tensor([PRIOR_MEAN]))
    if not torch.isfinite(estimate.gradient_norm) or estimate.gradient_norm > 1e-4:
        raise RuntimeError("tank calibration did not reach stationarity")
    rate = estimate.mode.item()
    if not 0 < DT * rate < 1:
        raise ValueError("calibrated exchange coefficient outside the mixing regime")

    def nominal(x: Tensor, u: Tensor, dt: float) -> Tensor:
        return x + direction[:, 0] * dt * (u[0] + rate * (x[0] - x[1]))

    def condition(values: Tensor) -> SingleTaskGP:
        # Fixed hyperparameters. Exact conditioning needs no further optimization.
        model = SingleTaskGP(
            Z,
            values[:, None],
            train_Yvar=torch.full_like(values[:, None], NOISE_VAR),
            covar_module=_kernel(),
            mean_module=ZeroMean(),
            input_transform=Normalize(d=3, bounds=bounds),
            outcome_transform=None,
        )
        return model.requires_grad_(False).eval()

    domain = Box(bounds[0].numpy(), bounds[1].numpy())
    physical = LinearDynamics(
        np.eye(2) + DT * rate * np.array([[-1.0, 1.0], [1.0, -1.0]]), DT * direction.numpy(), DT
    )
    gp = GPDynamics(condition(y), 2, 1, DT, "delta", domain, output_map=direction)
    hybrid = GPDynamics(
        condition(y - _nominal_transfer(Z, estimate.mode)),
        2,
        1,
        DT,
        "residual",
        domain,
        nominal=nominal,
        output_map=direction,
    )
    return TankModels(rate, physical, gp, hybrid, calibration)
