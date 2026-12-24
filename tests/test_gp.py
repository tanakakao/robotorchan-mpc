"""Exercise the pinned upstream APIs without importing them during fast collection."""

import pytest

pytestmark = pytest.mark.gp


def test_latent_posterior_and_jacobian() -> None:
    import torch

    from robotorchan_mpc.gp_probe import fit_transition

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = fit_transition()

    query = torch.tensor([[0.35, 0.45, 0.55]], dtype=torch.float64, requires_grad=True)
    latent = model.posterior(query, observation_noise=False)
    noisy = model.posterior(query, observation_noise=True)
    expected = torch.tensor([[0.44, 0.39025]], dtype=torch.float64)
    torch.testing.assert_close(latent.mean, expected, atol=0.005, rtol=0)
    assert latent.variance.shape == (1, 2)
    assert latent.variance.dtype == query.dtype and latent.variance.device == query.device
    assert torch.all(latent.variance > 0)
    torch.testing.assert_close(
        noisy.variance - latent.variance, torch.full_like(expected, 1e-5), atol=1e-10, rtol=0
    )

    def moments(point: torch.Tensor) -> torch.Tensor:
        posterior = model.posterior(point, observation_noise=False)
        return torch.cat((posterior.mean, posterior.variance), dim=-1)

    assert torch.autograd.gradcheck(moments, (query,), eps=1e-5, atol=1e-8, rtol=1e-4)
    gradient = torch.autograd.grad(latent.mean[0, 1], query)[0]
    assert gradient[0, 2].item() == pytest.approx(0.11, abs=0.02)


def test_physics_public_apis() -> None:
    import torch
    from robotorchan.physics import PhysicalLinearDynamics, physical_rollout

    # Continuous scalar Brownian motion, variance rate 2 per second.
    one = torch.ones((1, 1), dtype=torch.float64)
    dynamics = PhysicalLinearDynamics(F=0 * one, diffusion=2 * one, H=one)
    transition, covariance = dynamics.discretize(one.new_tensor(0.25))
    torch.testing.assert_close(transition, one)
    torch.testing.assert_close(covariance, 0.5 * one)

    # Constant forcing in the RHS closure. Test gradients across two RK4 steps.
    force = one.new_tensor([0.4], requires_grad=True)
    times = one.new_tensor([0.0, 0.25, 1.0])
    path = physical_rollout(lambda t, x: force, one[0], times)
    torch.testing.assert_close(path, one.new_tensor([[1.0], [1.1], [1.4]]))
    torch.testing.assert_close(torch.autograd.grad(path[-1, 0], force)[0], one[0])
