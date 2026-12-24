"""A deterministic stateful simulator, separate from nominal prediction."""

from ._validation import Array, check, scalar
from .dynamics import LinearDynamics


class LinearPlant:
    """Advance only on explicit calls to step, with caller-supplied applied inputs."""

    def __init__(self, model: LinearDynamics, x0: Array, *, t0: float = 0.0) -> None:
        self._model = model
        self.reset(x0, t0=t0)

    def reset(self, x0: Array, *, t0: float = 0.0) -> None:
        """Restart at a known state and time in seconds."""
        check("x0", x0, self._model.nx)
        self._time = scalar("t0", t0)
        self._state = x0.copy()

    @property
    def state(self) -> Array:
        """Copy of the true simulated state for evaluation."""
        return self._state.copy()

    @property
    def time(self) -> float:
        """Current simulation time in seconds."""
        return self._time

    def step(self, applied: Array, *, w: Array | None = None) -> Array:
        """Advance one interval atomically and return a copy of the new state."""
        next_time = scalar("next time", self.time + self._model.dt)
        if next_time <= self.time:
            raise ValueError("dt is too small to advance the clock")
        state = self._model.step(self._state, applied, w=w, t=self.time)
        self._state, self._time = state, next_time
        return self.state
