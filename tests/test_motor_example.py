"""Closed-loop causal replay with the optional upstream estimator and OSQP."""

import numpy as np
import pytest

pytest.importorskip("torch")

from robotorchan_mpc.motor_example import run_motor
from robotorchan_mpc.virtual_motor import MotorFault

pytestmark = pytest.mark.gp


def test_closed_loop_and_prefix_isolation():
    loads = np.where(np.arange(18) >= 9, 0.025, 0.0)
    normal = (MotorFault(),) * 18
    faults = tuple(
        MotorFault(0.75 if k >= 15 else 1.0, 0.6 if 7 <= k < 10 else 0.0, k in (10, 11))
        for k in range(18)
    )
    baseline = run_motor(loads, normal, seed=141)
    run = run_motor(loads, faults, seed=141)
    assert baseline.failure is run.failure is None
    # The first biased acquisition is tick 8 and cannot affect tick 8 control.
    np.testing.assert_array_equal(run.states[:10], baseline.states[:10])
    assert not np.allclose(run.decisions[9].estimate.mean, baseline.decisions[9].estimate.mean)
    assert not run.states.flags.writeable
    assert len(run.states) == 19
    previous = 0.0
    for k, d in enumerate(run.decisions):
        p = d.plan.problem
        assert p.t0 == k * 0.05 and d.tick == k
        assert p.previous[0] == previous
        assert all(r.available == k and r.acquired <= k for r in d.readings)
        np.testing.assert_array_equal(p.x0, d.estimate.mean)
        assert d.applied == d.fault.drive * d.plan.action[0]
        assert abs(d.applied - previous) <= 3.000001
        previous = d.applied
    assert run.decisions[15].applied != run.decisions[15].plan.action[0]
    assert all(r.available == 18 for r in run.final_readings)


def test_drive_loss_trips_physical_rate_check():
    faults = (MotorFault(),) * 3 + (MotorFault(drive=0.0), MotorFault())
    run = run_motor(np.zeros(5), faults, seed=1)
    assert run.failure == "physical constraint violation"
    assert len(run.decisions) == 4 and len(run.states) == 5
    assert run.decisions[-1].applied == 0.0
    assert run.decisions[-1].plan.feasible


def test_timeout_does_not_advance():
    run = run_motor(np.zeros(3), (MotorFault(),) * 3, seed=1, deadline_seconds=1e-15)
    assert run.failure == "TIMEOUT" and len(run.states) == 1
    assert run.decisions[0].applied is None
    with pytest.raises(ValueError):
        run_motor(np.zeros(3), (), seed=1)
