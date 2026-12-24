"""Offline CPU float64 GP fit on a synthetic, dimensionless one-step map."""

import torch
from robotorchan.models import SingleTaskGP


def fit_transition() -> SingleTaskGP:
    """Fit independent next-state outputs on a grid of (position, velocity, input)."""
    axis = torch.linspace(0, 1, 4, dtype=torch.float64, device="cpu")
    features = torch.cartesian_prod(axis, axis, axis)
    position, velocity, control = features.unbind(dim=-1)
    targets = torch.stack(
        (position + 0.2 * velocity, 0.8 * velocity + 0.1 * control.square()), dim=-1
    )
    # Fixed observation variance in output units squared, no process disturbance.
    model = SingleTaskGP(features, targets, train_Yvar=torch.full_like(targets, 1e-5))
    model.fit()
    model.eval()
    return model


if __name__ == "__main__":
    torch.manual_seed(17)
    model = fit_transition()
    query = torch.tensor([[0.35, 0.45, 0.55]], dtype=torch.float64, requires_grad=True)
    posterior = model.posterior(query, observation_noise=False)
    gradient = torch.autograd.grad(posterior.mean[0, 1], query)[0]
    print("Latent mean:", posterior.mean.tolist())
    print("Latent variance:", posterior.variance.tolist())
    print("Next velocity gradient [position, velocity, input]:", gradient.tolist())
