"""Clock, sensor and physical-state checks independent of the optional observer."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from robotorchan_mpc.virtual_motor import MotorFault, Sensor, VirtualMotor


def test_physical_transient_and_continuity():
    plant = VirtualMotor(seed=42, dt=0.025)
    x = np.array([1.0, 0.3])
    plant.reset(x)
    for k, (command, load, factor) in enumerate(
        [(5.0, 0.01, 1.0), (4.0, 0.0, 0.7), (-1.0, 0.02, 1.0), (0.0, 0.0, 0.0)]
    ):
        v = command * factor

        def rhs(t, state, v=v, load=load):
            speed, current = state
            return [
                (0.1 * current - 0.02 * speed - load) / 0.02,
                (v - current - 0.1 * speed) / 0.05,
            ]

        x = solve_ivp(rhs, (0, 0.025), x, rtol=1e-12, atol=1e-14).y[:, -1]
        assert plant.step(command, load=load, fault=MotorFault(drive=factor)) == v
        assert plant.time == (k + 1) * 0.025
        np.testing.assert_allclose(plant.state, x, atol=1e-11, rtol=0)


def test_sensor_timing_delayed_bias_and_loss():
    plant = VirtualMotor(seed=1, speed=Sensor(1, 2, 0.0), current=Sensor(2, 0, 0.0))
    assert [(r.channel, r.value) for r in plant.readings] == [("current", 0.0)]
    plant.step(3.0, fault=MotorFault(speed_bias=1.0))
    expected = plant.state[0] + 1.0
    assert not plant.readings
    plant.step(1.0, fault=MotorFault(drop_speed=True))
    speed, current = plant.readings
    assert (speed.acquired, speed.available, speed.value) == (0, 2, 0.0)
    assert (current.acquired, current.available, current.value) == (2, 2, plant.state[1])
    plant.step(0.0)
    assert plant.readings[0].value == expected
    assert plant.readings[0].acquired == 1
    plant.step(0.0)
    assert [r.channel for r in plant.readings] == ["current"]


def test_reset_queue_and_common_noise():
    p = VirtualMotor(seed=55)

    def trace():
        log = []
        for _ in range(6):
            log.append(p.readings)
            p.step(2.0)
        return log

    a = trace()
    p.reset()
    assert a == trace()
    p.reset()
    p.step(2.0, fault=MotorFault(drop_speed=True))
    p.step(2.0)
    assert p.readings == a[2][1:]
    p.step(2.0)
    assert p.readings == a[3]
    assert VirtualMotor(seed=56).readings != a[0]


def test_rejected_transition_is_atomic():
    p = VirtualMotor(seed=0)
    first = p.readings
    copy = p.state
    copy[:] = 10
    with pytest.raises(ValueError):
        p.step(2.0, load=np.nan)
    with pytest.raises(ValueError):
        p.reset(np.ones(3))
    assert p.tick == 0 and p.readings == first
    np.testing.assert_array_equal(p.state, np.zeros(2))


@pytest.mark.parametrize(
    "bad",
    [
        lambda: Sensor(0, 1, 0.1),
        lambda: Sensor(1, -1, 0.1),
        lambda: Sensor(1.5, 0, 0.1),
        lambda: Sensor(1, 1, -0.1),
        lambda: MotorFault(drive=1.1),
        lambda: MotorFault(speed_bias=np.inf),
        lambda: MotorFault(drop_speed=1),
        lambda: VirtualMotor(seed=True),
        lambda: VirtualMotor(seed=1, dt=0.0),
    ],
)
def test_invalid_parameters(bad):
    with pytest.raises(ValueError):
        bad()
