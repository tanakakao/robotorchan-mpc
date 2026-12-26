"""Clocked DC motor simulation with seeded, asynchronous sensor delivery."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ._validation import Array, check, scalar
from .dynamics import LinearDynamics


def motor_model(dt: float = 0.05) -> LinearDynamics:
    """ZOH model in rad/s and A, with voltage in V and resisting load in N m."""
    return LinearDynamics.from_continuous(
        np.array([[-1.0, 5.0], [-2.0, -20.0]]),
        np.array([[0.0], [20.0]]),
        dt,
        np.array([[-50.0], [0.0]]),
    )


@dataclass(frozen=True)
class Sensor:
    """Sample every period ticks starting at zero, deliver delay ticks later."""

    period: int
    delay: int
    noise_std: float

    def __post_init__(self) -> None:
        if (
            type(self.period) is not int
            or self.period < 1
            or type(self.delay) is not int
            or self.delay < 0
        ):
            raise ValueError("positive integer period and nonnegative integer delay required")
        if scalar("noise_std", self.noise_std) < 0:
            raise ValueError("negative sensor noise")


@dataclass(frozen=True)
class MotorFault:
    """Drive multiplier during the interval and speed sensor fault at its end."""

    drive: float = 1.0
    speed_bias: float = 0.0
    drop_speed: bool = False

    def __post_init__(self) -> None:
        if not 0 <= scalar("drive", self.drive) <= 1:
            raise ValueError("drive must lie in [0, 1]")
        scalar("speed_bias", self.speed_bias)
        if type(self.drop_speed) is not bool:
            raise ValueError("drop_speed must be boolean")


@dataclass(frozen=True)
class Reading:
    """One sensor value with integer acquisition and delivery ticks."""

    channel: Literal["speed", "current"]
    acquired: int
    available: int
    value: float


class VirtualMotor:
    """A single stateful simulation. Only delivered readings belong in the observer."""

    def __init__(
        self,
        *,
        seed: int,
        dt: float = 0.05,
        speed: Sensor = Sensor(1, 1, 0.1),
        current: Sensor = Sensor(2, 0, 0.03),
    ) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("nonnegative integer seed required")
        self._seed = seed
        self._model = motor_model(dt)
        self._sensors = (speed, current)
        self.reset()

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def time(self) -> float:
        return self.tick * self._model.dt

    @property
    def state(self) -> Array:
        """Ground truth for offline evaluation only."""
        return self._state.copy()

    @property
    def readings(self) -> tuple[Reading, ...]:
        """All arrivals at this tick. Repeated reads are idempotent."""
        return self._readings

    def _acquire(self, tick: int, state: Array, fault: MotorFault) -> tuple[Reading, ...]:
        # Both draws are keyed by tick, independent of dropout and sample schedule.
        noise = np.random.default_rng([self._seed, tick]).standard_normal(2)
        batch = []
        for i, sensor in enumerate(self._sensors):
            if tick % sensor.period or (i == 0 and fault.drop_speed):
                continue
            value = state[i] + noise[i] * sensor.noise_std + (fault.speed_bias if i == 0 else 0.0)
            batch.append(
                Reading(
                    "speed" if i == 0 else "current",
                    tick,
                    tick + sensor.delay,
                    scalar("reading", value),
                )
            )
        return tuple(batch)

    def reset(self, initial: Array | None = None) -> None:
        """Restart the clock, sensor stream and pending queue with the original seed."""
        state = np.zeros(2) if initial is None else check("initial", initial, 2).copy()
        batch = self._acquire(0, state, MotorFault())
        self._state = state
        self._tick = 0
        self._pending = tuple(r for r in batch if r.available > 0)
        self._readings = tuple(r for r in batch if r.available == 0)

    def step(self, command: float, *, load: float = 0.0, fault: MotorFault = MotorFault()) -> float:
        """Advance one interval and return the actual voltage from drive telemetry."""
        applied = scalar("command", command) * fault.drive
        tick = self.tick + 1
        if scalar("next time", tick * self._model.dt) <= self.time:
            raise ValueError("clock must advance")
        with np.errstate(over="raise", invalid="raise"):
            state = self._model.step(
                self._state, np.array([applied]), w=np.array([scalar("load", load)])
            )
            queue = self._pending + self._acquire(tick, state, fault)
        self._readings = tuple(r for r in queue if r.available == tick)
        self._pending = tuple(r for r in queue if r.available > tick)
        self._tick = tick
        self._state = state
        return applied
