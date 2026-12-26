"""Mixed design, budget accounting and independently scored closed-loop trials."""

import numpy as np
import pytest

pytestmark = pytest.mark.gp
torch = pytest.importorskip("torch")

from robotorchan_mpc.tuning import Episode, Settings, compare  # noqa: E402
from robotorchan_mpc.tuning_example import MANUAL, evaluate_panel  # noqa: E402


def test_budget_failures_and_seed():
    calls = []

    def objective(p):
        calls.append(p)
        if p == MANUAL[0]:
            return (Episode(0.1, "timeout"), Episode(0.3))
        return (Episode(2 + p.radius), Episode(3 + p.horizon * 0.1))

    state = torch.random.get_rng_state()
    results = compare(MANUAL[:5], objective, seed=31, failure_penalty=1.0, pool_size=20)
    assert torch.equal(state, torch.random.get_rng_state())
    assert len(calls) == 15
    assert [r.method for r in results] == ["manual", "random", "bo"]
    for search in results:
        assert len(search.trials) == len({t.settings for t in search.trials}) == 5
        for trial in search.trials:
            assert len(trial.episodes) == 2
            assert type(trial.settings.horizon) is int
            assert all(0 <= v <= 1 for v in trial.settings.features())
    manual, random, bo = results
    assert manual.trials[0].score == pytest.approx(0.7)
    assert manual.trials[0].failed
    assert manual.best is not None and not manual.best.failed and manual.best.score > 0.7
    assert random.trials[:3] == bo.trials[:3]
    assert compare(MANUAL[:5], objective, seed=31, failure_penalty=1.0, pool_size=20) == results


def test_no_eligible_winner():
    searches = compare(
        MANUAL[:4],
        lambda p: (Episode(p.radius, "violation"),),
        seed=17,
        failure_penalty=5.0,
        pool_size=8,
    )
    assert all(search.best is None and len(search.trials) == 4 for search in searches)


def test_panel_size_must_match():
    with pytest.raises(ValueError, match="count"):
        compare(MANUAL[:4], lambda p: (Episode(1.0),) * p.horizon, seed=1, failure_penalty=1.0)


@pytest.mark.parametrize(
    "args",
    [
        (0.0, 2, 0.1),
        (101.0, 3, 0.1),
        (1.0, 2.1, 0.1),
        (1.0, 7, 0.1),
        (1.0, 2, -0.01),
        (1.0, 2, np.nan),
        (1.0, 2, 0.181),
    ],
)
def test_bad_settings(args):
    with pytest.raises(ValueError):
        Settings(*args)


@pytest.mark.parametrize(
    "manual,penalty,size",
    [(MANUAL[:3], 1.0, 10), (MANUAL, 0.0, 10), (MANUAL, 1.0, 5), (MANUAL[:2] * 2, 1.0, 10)],
)
def test_bad_search(manual, penalty, size):
    with pytest.raises(ValueError):
        compare(manual, lambda p: (Episode(1.0),), seed=42, failure_penalty=penalty, pool_size=size)


def test_independent_one_step_cost_and_hidden_disturbance():
    # At high Q/R the first action saturates the 0.45 change bound.
    paths = np.array([[0.05], [-0.05], [0.7]])
    episodes = evaluate_panel(Settings(100.0, 2, 0.0), paths)
    for episode, w in zip(episodes, paths[:, 0], strict=True):
        state = 0.85 * 0.35 + 0.4 * 0.45 + w
        assert episode.cost == pytest.approx((state - 0.95) ** 2 + 0.12 * 0.45**2, abs=1e-7)
        assert episode.failure == ("state violation" if state > 1 else None)


def test_timeout_is_counted_and_each_path_restarts():
    paths = np.zeros((2, 3))
    assert (
        evaluate_panel(MANUAL[0], paths, deadline_seconds=1e-15) == (Episode(0.0, "TIMEOUT"),) * 2
    )
    a, b = evaluate_panel(MANUAL[0], paths)
    assert a == b and a.failure is None and a.cost > 0


def test_score_accumulates_to_terminal_step():
    episodes = evaluate_panel(Settings(100.0, 2, 0.0), np.zeros((1, 2)))
    # Both moves saturate their rate limits. The second input is 0.90.
    x1 = 0.85 * 0.35 + 0.4 * 0.45
    x2 = 0.85 * x1 + 0.4 * 0.90
    expected = (x1 - 0.95) ** 2 + (x2 - 0.95) ** 2 + 0.04 * (0.45**2 + 0.90**2) + 0.08 * 2 * 0.45**2
    assert episodes[0].cost == pytest.approx(expected, abs=1e-7)
