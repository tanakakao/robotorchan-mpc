"""Compare causal filtering to conditioning a stacked joint Gaussian."""

import numpy as np
import pytest

from robotorchan_mpc import Box, HorizonProblem, LinearDynamics, QuadraticCost

pytestmark = pytest.mark.gp
pytest.importorskip("robotorchan")

from robotorchan_mpc.estimation import GaussianBelief, estimate_state  # noqa: E402

model = LinearDynamics(
    np.array([[1.0, 0.5], [0.0, 1.0]]), np.array([[0.125], [0.5]]), 0.5, np.array([[0.1], [0.4]])
)
prior = GaussianBelief(np.array([0.3, -0.6]), np.array([[0.5, 0.05], [0.05, 0.2]]))
U = np.array([[0.7], [-0.3], [0.2], [0.1]])
W = np.array([[0.1], [0.4], [-0.1], [0.3]])
H = np.array([[1.0, 0.0], [1.0, 0.3]])
Q = np.array([[0.03, 0.01], [0.01, 0.02]])
R = np.array([[0.08, -0.02], [-0.02, 0.12]])
Y = np.array([[0.7, 0.6], [0.1, np.nan], [np.nan, np.nan], [0.3, 0.4], [0.9, 0.8]])
arrivals = np.array([[0, 3], [2, 1], [2, 2], [4, 3], [4, 6]], dtype=np.int64)


def estimate(k, y=Y):
    return estimate_state(
        model,
        prior,
        U[:k],
        y,
        H=H,
        process_covariance=Q,
        measurement_covariance=R,
        arrivals=arrivals,
        W=W[:k],
    )


@pytest.mark.parametrize("k", range(5))
def test_joint_conditioning(k):
    from scipy.linalg import block_diag

    # Map independent prior and process errors to the entire trajectory.
    n = k + 1
    L = np.block(
        [
            [
                np.linalg.matrix_power(model.A, i - j) if i >= j else np.zeros_like(Q)
                for j in range(n)
            ]
            for i in range(n)
        ]
    )
    P = L @ block_diag(prior.covariance, *([Q] * k)) @ L.T
    mu = prior.mean if not k else model.rollout(prior.mean, U[:k], W=W[:k]).ravel()
    mask = ((arrivals[:n] <= k) & np.isfinite(Y[:n])).ravel()
    C = np.kron(np.eye(n), H)[mask]
    S = C @ P @ C.T + np.kron(np.eye(n), R)[mask][:, mask]
    gain = np.linalg.solve(S, C @ P[:, -2:]).T
    expected = mu[-2:] + gain @ (Y[:n].ravel()[mask] - C @ mu)
    belief = estimate(k)
    np.testing.assert_allclose(belief.mean, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        belief.covariance, P[-2:, -2:] - gain @ C @ P[:, -2:], atol=1e-12, rtol=1e-12
    )
    assert not belief.mean.flags.writeable and not belief.covariance.flags.writeable


def test_availability_and_snapshot():
    altered = Y.copy()
    altered[0, 1] = 90.0
    altered[3:] = np.inf
    old = estimate(2)
    changed = estimate(2, altered)
    np.testing.assert_array_equal(old.mean, changed.mean)
    np.testing.assert_array_equal(old.covariance, changed.covariance)
    altered[3:] = Y[3:]
    assert not np.allclose(estimate(3).mean, estimate(3, altered).mean)
    np.testing.assert_array_equal(old.mean, estimate(2).mean)


def test_position_only_then_dropout_and_mpc():
    from robotorchan_mpc.linear_mpc import LinearMPC

    m = LinearDynamics(model.A, model.B, model.dt)

    def observe(k):
        return estimate_state(
            m,
            prior,
            U[:k],
            np.array([[0.8], [np.nan]]),
            H=H[:1],
            process_covariance=Q,
            measurement_covariance=R[:1, :1],
        )

    first, now = observe(0), observe(1)
    assert first.mean[1] != prior.mean[1]
    np.testing.assert_allclose(now.mean, m.step(first.mean, U[0]))
    np.testing.assert_allclose(now.covariance, m.A @ first.covariance @ m.A.T + Q)
    p = HorizonProblem(
        model=m,
        model_version="position",
        x0=now.mean,
        previous=U[0],
        t0=m.dt,
        cost=QuadraticCost(np.eye(2), np.eye(1), np.eye(2)),
        x_ref=np.zeros((4, 2)),
        u_ref=np.zeros((3, 1)),
        state_bounds=Box(-5 * np.ones(2), 5 * np.ones(2)),
        input_bounds=Box(-np.ones(1), np.ones(1)),
        change_bounds=Box(-0.2 * np.ones(1), 0.2 * np.ones(1)),
    )
    plan = LinearMPC().solve(p)
    assert plan.action is not None
    np.testing.assert_allclose(plan.X[0], now.mean, atol=1e-7)
    assert abs(plan.action[0] - U[0, 0]) <= 0.200001


@pytest.mark.parametrize(
    "key,value",
    [
        ("arrivals", arrivals - 1),
        ("arrivals", arrivals.astype(float)),
        ("arrivals", arrivals[:1]),
        ("observations", Y[:2]),
        ("observations", Y.astype(np.float32)),
        ("observations", np.full_like(Y, np.inf)),
        ("applied", U.ravel()),
        ("W", None),
        ("process_covariance", -Q),
        ("process_covariance", np.triu(Q)),
        ("measurement_covariance", np.zeros_like(R)),
        ("H", H[:, :1]),
    ],
)
def test_invalid_history(key, value):
    args = dict(
        applied=U,
        observations=Y,
        H=H,
        process_covariance=Q,
        measurement_covariance=R,
        arrivals=arrivals,
        W=W,
    )
    args[key] = value
    with pytest.raises(ValueError):
        estimate_state(model, prior, **args)
