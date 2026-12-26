"""Independent calibration, unit, conservation and feedback checks."""

from dataclasses import replace

import numpy as np
import pytest

from robotorchan_mpc import Box, HorizonProblem, QuadraticCost
from robotorchan_mpc.nonlinear_mpc import NonlinearMPC

pytestmark = pytest.mark.gp
torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def tanks():
    from robotorchan_mpc.tank_example import fit_tanks

    return fit_tanks()


def test_calibration_and_conditional_reference(tanks) -> None:
    """Solve generalized ridge regression and condition the residual independently."""
    from robotorchan_mpc.tank_example import training_data

    features, observed = training_data()
    z, y = features.numpy(), observed.numpy()

    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        distance = (a[:, None, :] - b[None, :, :]) / np.array([2.0, 2.0, 0.6])
        return 0.04 * np.exp(-np.sum(distance**2, axis=2) / (2 * 0.6**2))

    C = kernel(z, z) + 4e-6 * np.eye(len(z))
    design = 0.5 * (z[:, 0] - z[:, 1])
    response = y - 0.5 * z[:, 2]
    precision_design = np.linalg.solve(C, design)
    rate = (precision_design @ response + 0.15 / 0.05**2) / (
        precision_design @ design + 1 / 0.05**2
    )
    assert tanks.rate == pytest.approx(rate, abs=1e-7)
    point = np.array([[1.47, 0.53, 0.14]])
    cross = kernel(point, z)[0]
    weights = np.linalg.solve(C, cross)
    expected = 0.5 * (rate * 0.94 + 0.14) + weights @ (response - design * rate)
    variance = 0.04 - weights @ cross
    out = tanks.hybrid.linearized_rollout(
        features.new_tensor([1.47, 0.53]), features.new_tensor([[0.14]])
    )
    np.testing.assert_allclose(
        out.mean[1].detach(), [1.47 - expected, 0.53 + expected], atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        out.marginal[1].detach(), variance * np.array([[1, -1], [-1, 1]]), atol=1e-10, rtol=0
    )


def test_units_and_conservation(tanks) -> None:
    # Pump alone at equal volumes, 0.2 L/s for 0.5 s transfers 0.1 L.
    np.testing.assert_allclose(
        tanks.physical.step(np.ones(2), np.array([0.2])), [0.9, 1.1], atol=1e-14
    )
    x = torch.tensor([1.47, 0.53], dtype=torch.double)
    U = x.new_tensor([[0.14], [-0.12], [0.21]])
    for predictor in (tanks.gp, tanks.hybrid):
        out = predictor.linearized_rollout(x, U)
        torch.testing.assert_close(out.mean.sum(1), x.new_full((4,), 2.0), atol=1e-13, rtol=0)
        totals = torch.kron(torch.eye(4, dtype=x.dtype), x.new_ones((1, 2)))
        torch.testing.assert_close(totals @ out.joint, x.new_zeros((4, 8)), atol=1e-13, rtol=0)
        assert out.marginal[-1, 0, 0] > 0
    nominal = tanks.physical.rollout(x.numpy(), U.numpy())
    np.testing.assert_allclose(nominal.sum(1), 2.0, atol=1e-13, rtol=0)


def test_residual_gradient_and_bridge(tanks) -> None:
    gp = tanks.hybrid
    x = torch.tensor([0.72, 1.28], dtype=torch.double, requires_grad=True)
    u = x.new_tensor([0.11], requires_grad=True)
    assert torch.autograd.gradcheck(gp.step, (x, u), eps=1e-5, atol=1e-7, rtol=1e-5)
    A, B = gp.as_nonlinear().linearize(x.detach().numpy(), u.detach().numpy())
    np.testing.assert_allclose(A.sum(0), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(B.sum(0), 0.0, atol=1e-12, rtol=0)


def test_malformed_mapping(tanks) -> None:
    gp = tanks.hybrid
    for mapping in (
        None,
        torch.ones((1, 2), dtype=torch.double),
        torch.ones((2, 1)),
        torch.full((2, 1), torch.nan, dtype=torch.double),
    ):
        with pytest.raises(ValueError):
            replace(gp, output_map=mapping)
    with pytest.raises(ValueError):
        replace(gp, nominal=None)
    with pytest.raises(ValueError):
        replace(gp, target="delta")
    broken = replace(gp, nominal=lambda x, u, dt: x[:1])
    with pytest.raises(ValueError):
        broken.step(torch.ones(2, dtype=torch.double), torch.zeros(1, dtype=torch.double))


def test_matched_control(tanks) -> None:
    from robotorchan_mpc.tank_example import transfer

    controller = NonlinearMPC()
    for name, model in (
        ("physical", tanks.physical),
        ("gp", tanks.gp.as_nonlinear()),
        ("hybrid", tanks.hybrid.as_nonlinear()),
    ):
        p = HorizonProblem(
            model=model,
            model_version=name,
            x0=np.array([1.47, 0.53]),
            x_ref=np.ones((4, 2)),
            u_ref=np.zeros((3, 1)),
            previous=np.zeros(1),
            state_bounds=Box(np.zeros(2), 2 * np.ones(2)),
            input_bounds=Box(np.array([-0.25]), np.array([0.25])),
            cost=QuadraticCost(np.eye(2), 0.1 * np.eye(1), 2 * np.eye(2)),
        )
        for _ in range(4):
            plan = controller.solve(p)
            action = plan.action
            assert action is not None
            volume = transfer(torch.tensor(np.r_[p.x0, action])).item()
            p = replace(p, x0=p.x0 + np.array([-volume, volume]), previous=action, t0=p.t0 + 0.5)
        assert abs(p.x0[0] - 1) < 0.05
