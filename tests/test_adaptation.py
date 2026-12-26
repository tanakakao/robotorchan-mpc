"""Online publication gates and a matched, changed-load closed-loop comparison."""

import numpy as np
import pytest

pytestmark = pytest.mark.gp
pytest.importorskip("torch")

from robotorchan_mpc.adaptation_example import regulator, simulate  # noqa: E402

zero = np.zeros(1)


def test_predict_then_publish():
    learner = regulator()
    version, old = learner.snapshot()
    x = np.array([0.02])
    u = np.array([-0.032])
    before = old.step(x, u)
    result = learner.observe(0, x, u, before + 0.18)
    assert result.status == "forgot"
    assert version == "load/0" and result.version == learner.version == "load/1"
    assert result.innovation > 3.5
    np.testing.assert_array_equal(before, old.step(x, u))
    assert learner.snapshot()[1].step(x, u)[0] > before[0] + 0.05


def test_innovation_and_accumulation():
    learner = regulator()
    for k in range(2):
        forecast = learner.snapshot()[1].step(zero, zero)
        result = learner.observe(k, zero, zero, forecast + 0.075)
        # Ten calibration observations plus k accepted readings at one inducing point.
        # Unit prior precision, up to the inducing jitter.
        variance = 0.0009 + 1 / (1 + (10 + k) / 0.0009)
        assert result.innovation == pytest.approx(0.075 / np.sqrt(variance), rel=0.002)
        assert result.status == ("updated" if k == 0 else "forgot")


@pytest.mark.parametrize("budget,reading,reason", [(1e-15, 0.18, "timeout"), (1.0, 3.0, "outlier")])
def test_rejection_consumes_sample_without_publication(budget, reading, reason):
    learner = regulator(budget_seconds=budget)
    version, dyn = learner.snapshot()
    initial = dyn.step(zero, zero)
    result = learner.observe(5, zero, zero, zero + reading)
    assert result.status == reason and result.version == learner.version == version
    if reason == "timeout":
        assert result.elapsed_seconds > budget
    np.testing.assert_array_equal(learner.snapshot()[1].step(zero, zero), initial)
    for stale in [4, 5]:
        with pytest.raises(ValueError):
            learner.observe(stale, zero, zero, zero)


@pytest.mark.parametrize("value", [0.0, -1.0, np.inf, np.nan, True])
def test_invalid_budget(value):
    with pytest.raises(ValueError):
        regulator(budget_seconds=value)


def test_invalid_data_and_outlier_leave_detector_unchanged():
    learner = regulator()
    for bad in [np.ones(2), np.array([np.nan]), zero.astype(np.float32), zero + 3]:
        with pytest.raises(ValueError):
            learner.observe(0, bad, zero, zero)
    assert learner.observe(0, zero, zero, zero + 3).status == "outlier"
    assert learner.observe(1, zero, zero, zero + 0.075).status == "updated"


def test_changed_load():
    fixed, adaptive = (simulate(np.zeros(10), adaptive=a) for a in [False, True])
    assert fixed.failure is adaptive.failure is None
    assert fixed.versions == ["load/0"] * 10
    assert adaptive.versions == [f"load/{k}" for k in range(10)]
    assert adaptive.updates[3].status == "forgot"
    np.testing.assert_allclose(adaptive.inputs[:4], fixed.inputs[:4], atol=1e-5)
    assert np.linalg.norm(adaptive.states[4:]) < 0.7 * np.linalg.norm(fixed.states[4:])
    for trace in (fixed, adaptive):
        np.testing.assert_allclose(
            trace.states[1:],
            0.8 * trace.states[:-1] + 0.5 * trace.inputs + 0.18 * (np.arange(10) >= 3),
            atol=1e-12,
        )
        assert np.max(np.abs(np.diff(trace.inputs, prepend=0.0))) <= 0.600001


def test_large_epistemic_uncertainty_reduces_drift_score():
    learner = regulator()
    x, u = np.array([0.2]), np.array([-0.32])
    before = learner.snapshot()[1].step(x, u)
    result = learner.observe(0, x, u, before + 0.18)
    assert result.status == "updated"
    assert 0 < result.innovation < 2


def test_nonfinite_score_is_never_published():
    learner = regulator()
    result = learner.observe(0, zero, zero, np.array([1e308]))
    assert result.status == "numerical_failure" and learner.version == "load/0"
