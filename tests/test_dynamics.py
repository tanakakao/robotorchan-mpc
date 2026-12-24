"""Analytic references for zero-order hold, pure prediction and simulation."""

import numpy as np
import pytest

from robotorchan_mpc import LinearDynamics, LinearPlant


def test_singular_double_integrator_and_piecewise_forcing() -> None:
    # Position in m, velocity in m/s. Both channels are accelerations in m/s^2.
    model = LinearDynamics.from_continuous(
        np.array([[0.0, 1.0], [0.0, 0.0]]),
        np.array([[0.0], [1.0]]),
        0.5,
        np.array([[0.0], [-1.0]]),
    )
    np.testing.assert_allclose(model.A, [[1, 0.5], [0, 1]], rtol=0, atol=1e-14)
    np.testing.assert_allclose(model.B, [[0.125], [0.5]], rtol=0, atol=1e-14)
    np.testing.assert_allclose(model.E, -model.B, rtol=0, atol=1e-14)
    x0 = np.array([1.0, -1.0])
    U = np.array([[3.0], [-2.0], [1.0]])
    W = np.array([[1.0], [0.0], [-1.0]])
    # Constant acceleration +2, -2, +2 in successive half-second intervals.
    X = model.rollout(x0, U, W=W, t0=12.5)
    np.testing.assert_allclose(X, [[1, -1], [0.75, 0], [0.5, -1], [0.25, 0]], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(x0, [1, -1])
    np.testing.assert_array_equal(U[:, 0], [3, -2, 1])
    np.testing.assert_array_equal(W[:, 0], [1, 0, -1])


def test_analytic_decay_multiple_inputs() -> None:
    model = LinearDynamics.from_continuous(np.array([[-2.0]]), np.array([[2.0, -4.0]]), 0.1)
    U = np.tile([3.0, 1.0], (20, 1))
    # x' = -2(x-1), x(0)=4.
    expected = 1 + 3 * np.exp(-2 * np.arange(21) * 0.1)
    np.testing.assert_allclose(model.rollout(np.array([4.0]), U)[:, 0], expected, rtol=1e-13)


def test_state_snapshot_and_atomic_step() -> None:
    A, x = np.eye(1), np.ones(1)
    model = LinearDynamics(A, A, 0.25, A)
    plant = LinearPlant(model, x, t0=5.0)
    A.fill(0)
    x.fill(0)
    with pytest.raises(ValueError):
        model.B[0, 0] = 9.0
    with pytest.raises(ValueError):
        plant.step(x)  # No implicit zero disturbance.
    assert plant.time == 5.0
    np.testing.assert_array_equal(plant.state, [1])
    result = plant.step(np.array([2.0]), w=np.array([-0.5]))
    result.fill(0)
    assert plant.time == 5.25
    np.testing.assert_array_equal(plant.state, [2.5])
    plant.reset(x)
    assert plant.time == 0
    np.testing.assert_array_equal(plant.state, [0])


@pytest.mark.parametrize("dt", [0, -1.0, np.nan, np.inf, True, np.ones(1)])
def test_bad_period(dt: float) -> None:
    with pytest.raises(ValueError):
        LinearDynamics.from_continuous(np.eye(1), np.eye(1), dt)
    with pytest.raises(ValueError):
        LinearDynamics(np.eye(1), np.eye(1), dt)


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((1, 2)),
        np.eye(2, dtype=np.float32),
        np.eye(2, dtype=int),
        np.eye(0),
        np.array([[np.inf]]),
    ],
)
def test_bad_matrices(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        LinearDynamics(bad, np.eye(len(bad)), 1.0)


def test_bad_rollouts() -> None:
    model = LinearDynamics(np.eye(2), np.ones((2, 1)), 1.0)
    x0, U = np.ones(2), np.ones((3, 1))
    for invalid in (U.ravel(), U[:0], U.T, U * np.nan, U.astype(np.float32)):
        with pytest.raises(ValueError):
            model.rollout(x0, invalid)
    with pytest.raises(ValueError):
        model.rollout(x0[:, None], U)
    with pytest.raises(ValueError):
        model.rollout(x0, U, t0=np.inf)
    with pytest.raises(ValueError):
        model.rollout(x0, U, W=U)
    with pytest.raises(ValueError):
        LinearDynamics(model.A, model.B, 1.0, model.B).rollout(x0, U, W=U[:1])
    with pytest.raises(ValueError):
        LinearDynamics(model.A, U, 1.0)
