"""Integration and analytic references for latent GP trajectories."""

from dataclasses import replace

import numpy as np
import pytest

from robotorchan_mpc import Box, HorizonProblem, QuadraticCost
from robotorchan_mpc.nonlinear_mpc import NonlinearMPC

pytestmark = pytest.mark.gp
torch = pytest.importorskip("torch")


def box(n: int) -> Box:
    return Box(-np.ones(n), np.ones(n))


@pytest.fixture(scope="module")
def exact():
    from botorch.models.transforms.input import Normalize
    from botorch.models.transforms.outcome import Standardize
    from robotorchan.models import SingleTaskGP

    from robotorchan_mpc.gp_dynamics import GPDynamics

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        axis = torch.linspace(-1, 1, 6, dtype=torch.double)
        Z = torch.cartesian_prod(axis, axis)
        delta = (-0.2 * Z[:, 0] + 0.35 * Z[:, 1])[:, None]
        model = SingleTaskGP(
            Z,
            delta,
            train_Yvar=torch.full_like(delta, 1e-5),
            input_transform=Normalize(d=2),
            outcome_transform=Standardize(m=1),
        )
        model.fit()
        model.eval()
    return GPDynamics(model, 1, 1, 1.0, "delta", box(2))


def test_transforms_multistep_and_bridge(exact) -> None:
    x = torch.tensor([0.43], dtype=torch.double, requires_grad=True)
    U = torch.tensor([[-0.1], [0.25], [-0.35]], dtype=torch.double, requires_grad=True)
    prediction = exact.linearized_rollout(x, U)
    reference = [0.43]
    for u in [-0.1, 0.25, -0.35]:
        reference.append(0.8 * reference[-1] + 0.35 * u)
    np.testing.assert_allclose(prediction.mean.detach()[:, 0], reference, atol=0.005, rtol=0)
    direct = exact.model.posterior(torch.cat((x, U[0]))[None, :], observation_noise=False)
    torch.testing.assert_close(prediction.mean[1], x + direct.mean[0])
    torch.testing.assert_close(prediction.marginal[1], direct.variance, atol=1e-11, rtol=0)
    assert torch.autograd.gradcheck(exact.rollout, (x, U), eps=1e-5, atol=1e-7, rtol=1e-5)
    assert torch.autograd.gradcheck(
        lambda u: exact.linearized_rollout(x, u).joint, (U,), eps=1e-5, atol=1e-8, rtol=1e-4
    )
    bridge = exact.as_nonlinear()
    A, B = bridge.linearize(np.array([0.43]), np.array([-0.1]))
    np.testing.assert_allclose([A.item(), B.item()], [0.8, 0.35], atol=0.01, rtol=0)


def test_variational_prediction() -> None:
    from robotorchan.models import SingleTaskVariationalGP

    from robotorchan_mpc.gp_dynamics import GPDynamics

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        axis = torch.linspace(0, 1, 6, dtype=torch.double)
        features = torch.cartesian_prod(axis, axis)
        targets = features @ torch.tensor([[0.6], [0.3]], dtype=torch.double)
        model = SingleTaskVariationalGP(features, targets, inducing_points=16)
        model.fit(epochs=100)
        model.eval()
        gp = GPDynamics(model, 1, 1, 1.0, "next", Box(np.zeros(2), np.ones(2)))
        x = axis.new_tensor([0.43])
        U = axis.new_tensor([[0.33], [0.61]], requires_grad=True)
        result = gp.linearized_rollout(x, U)
        np.testing.assert_allclose(
            result.mean.detach()[:, 0], [0.43, 0.357, 0.3972], atol=0.04, rtol=0
        )
        assert torch.all(result.marginal[1:] > 0)
        assert torch.autograd.gradcheck(gp.rollout, (x, U), eps=1e-5, atol=1e-7, rtol=1e-5)
        assert torch.autograd.gradcheck(
            lambda u: gp.linearized_rollout(x, u).joint, (U,), eps=1e-5, atol=1e-8, rtol=1e-4
        )


def test_two_output_exact() -> None:
    from robotorchan_mpc.gp_dynamics import GPDynamics
    from robotorchan_mpc.gp_probe import fit_transition

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        gp = GPDynamics(fit_transition(), 2, 1, 1.0, "next", Box(np.zeros(3), np.ones(3)))
        x = torch.tensor([0.25, 0.4], dtype=torch.double)
        U = x.new_tensor([[0.55], [0.35], [0.7]])
        result = gp.linearized_rollout(x, U)
        truth = [(0.25, 0.4)]
        for u in [0.55, 0.35, 0.7]:
            p, v = truth[-1]
            truth.append((p + 0.2 * v, 0.8 * v + 0.1 * u**2))
        np.testing.assert_allclose(result.mean.detach(), truth, atol=0.005, rtol=0)
        assert result.joint.shape == (8, 8)
        assert result.marginal.shape == (4, 2, 2)
        expected = gp.model.posterior(x.new_tensor([[0.25, 0.4, 0.55]])).variance[0]
        torch.testing.assert_close(result.marginal[1], torch.diag(expected), atol=1e-10, rtol=0)


@pytest.mark.parametrize("interleaved", [True, False])
def test_repeated_query_shared_correlated_bias(interleaved: bool) -> None:
    from botorch.models.model import Model
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from gpytorch.distributions import MultitaskMultivariateNormal
    from linear_operator.operators import DenseLinearOperator

    from robotorchan_mpc.gp_dynamics import GPDynamics

    C = torch.tensor([[1.0, 0.3], [0.3, 2.0]], dtype=torch.double)

    class Bias(Model):
        num_outputs = 2

        def posterior(self, X, *, observation_noise):
            assert not observation_noise
            ones = X.new_ones((len(X), len(X)))
            K = torch.kron(ones, C) if interleaved else torch.kron(C, ones)
            return GPyTorchPosterior(
                MultitaskMultivariateNormal(
                    X[:, :2] * 0, DenseLinearOperator(K), interleaved=interleaved
                )
            )

    gp = GPDynamics(Bias().eval(), 2, 1, 1.0, "delta", box(3))
    out = gp.linearized_rollout(C.new_zeros(2), C.new_zeros((3, 1)))
    t = C.new_tensor([0, 1, 2, 3])
    torch.testing.assert_close(out.joint, torch.kron(torch.outer(t, t), C))
    torch.testing.assert_close(out.marginal[-1], 9 * C)


def test_rejections(exact) -> None:
    from robotorchan_mpc.gp_dynamics import _covariance

    x = torch.ones(1, dtype=torch.double)
    for bad in (2 * x, x.float(), x * torch.nan, x[:, None]):
        with pytest.raises(ValueError):
            exact.step(bad, x)
    with pytest.raises(ValueError):
        replace(exact, target="derivative")
    with pytest.raises(ValueError):
        _covariance(-torch.eye(2, dtype=torch.double), 2)


def test_closed_loop(exact) -> None:
    one = np.eye(1)
    p = HorizonProblem(
        model=exact.as_nonlinear(),
        model_version="grid-17",
        x0=np.array([0.73]),
        previous=np.zeros(1),
        x_ref=np.zeros((4, 1)),
        u_ref=np.zeros((3, 1)),
        state_bounds=box(1),
        input_bounds=Box(np.array([-0.6]), np.array([0.6])),
        cost=QuadraticCost(one, 0.1 * one, 2 * one),
    )
    mpc = NonlinearMPC()
    for _ in range(6):
        plan = mpc.solve(p)
        assert plan.action is not None
        p = replace(p, x0=0.8 * p.x0 + 0.35 * plan.action, previous=plan.action, t0=p.t0 + 1)
    assert abs(p.x0[0]) < 0.01 * 0.73 * 0.8**6
    rejected = mpc.solve(replace(p, x0=np.array([1.2]), state_bounds=Box(-2 * one[0], 2 * one[0])))
    assert rejected.action is None
