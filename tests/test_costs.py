"""Independent horizon indexing and weight checks."""

import numpy as np
import pytest

from robotorchan_mpc import Box, QuadraticCost, input_changes


def test_tracking_terms_and_previous_input() -> None:
    cost = QuadraticCost(
        Q=np.array([[2.0, 1.0], [1.0, 1.0]]),
        R=3.0 * np.eye(1),
        P=np.diag([5.0, 7.0]),
        S=2.0 * np.eye(1),
    )
    X = np.array([[2.0, 4.0], [-1.0, 5.0], [3.0, 6.0]])
    U = np.array([[3.0], [1.0]])
    previous = np.array([2.0])
    value = cost.evaluate(
        X,
        U,
        x_ref=np.array([[1.0, 2.0], [0.0, 4.0], [1.0, 5.0]]),
        u_ref=np.array([[2.0], [-1.0]]),
        previous=previous,
    )
    # Stage errors (1,2), (-1,1), terminal error (2,1), input errors 1 and 2.
    assert value == (10 + 1) + (20 + 7) + 3 * (1 + 4) + 2 * (1 + 4)
    np.testing.assert_array_equal(input_changes(U, previous), [[1], [-2]])


def test_one_stage_multi_input_and_singular_penalty() -> None:
    cost = QuadraticCost(np.ones((2, 2)), np.eye(2), np.zeros((2, 2)))
    X = np.array([[2.0, -2.0], [50.0, 10.0]])
    U = np.array([[1.0, -3.0]])
    assert (
        cost.evaluate(X, U, x_ref=np.zeros_like(X), u_ref=np.zeros_like(U), previous=np.ones(2))
        == 10
    )
    for bad in (X[:1], X.ravel(), X * np.nan):
        with pytest.raises(ValueError):
            cost.evaluate(X, U, x_ref=bad, u_ref=U, previous=np.ones(2))


@pytest.mark.parametrize(
    ("name", "matrix"),
    [
        ("Q", np.array([[1.0, 2.0], [0.0, 1.0]])),
        ("Q", np.array([[1.0, 2.0], [2.0, 1.0]])),
        ("P", -np.eye(2)),
        ("P", np.eye(1)),
        ("R", np.diag([0.0, 1.0])),
        ("S", np.eye(1)),
        ("S", -np.eye(2)),
        ("S", np.full((2, 2), np.nan)),
    ],
)
def test_bad_weights(name: str, matrix: np.ndarray) -> None:
    weights = dict.fromkeys(("Q", "R", "P", "S"), np.eye(2))
    weights[name] = matrix
    with pytest.raises(ValueError):
        QuadraticCost(**weights)


def test_signed_box_residual() -> None:
    box = Box(np.array([-1.0, 0.0]), np.array([1.0, 2.0]))
    np.testing.assert_array_equal(
        box.residual(np.array([[-2.0, 4.0], [0.0, 2.0]])), [[1, 2], [-1, 0]]
    )
    with pytest.raises(ValueError):
        box.residual(np.ones((2, 1)))
    with pytest.raises(ValueError):
        Box(np.ones(1), np.zeros(1))
    with pytest.raises(ValueError):
        Box(np.zeros(1), np.ones(2))


def test_rank_deficient_gram_and_unresolved_input_weight() -> None:
    gram = np.outer([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    cost = QuadraticCost(gram, np.eye(2), gram)
    np.testing.assert_array_equal(cost.Q, gram)
    with pytest.raises(ValueError, match="positive definite"):
        QuadraticCost(gram, np.diag([1.0, 1e-20]), gram)
