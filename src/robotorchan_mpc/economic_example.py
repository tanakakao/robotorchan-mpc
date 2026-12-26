"""Half-hour pumping with announced withdrawals and time-of-use electricity prices."""

from dataclasses import dataclass

import numpy as np

from ._validation import Array, check
from .constraints import Box
from .controllers import HorizonProblem, SolveStatus
from .costs import QuadraticCost
from .dynamics import LinearDynamics
from .linear_mpc import LinearMPC
from .simulation import LinearPlant

HOURS = 0.5
ENERGY_PER_VOLUME = 1.5  # kWh / m³
WEAR = 0.01  # USD per hour per (m³/h)²
ONE = np.eye(1)
TANK = LinearDynamics(ONE, HOURS * ONE, HOURS * 3600, -HOURS * ONE)


@dataclass(frozen=True)
class PumpRun:
    """Realized inventory, flow, expenditure and any failed decision."""

    inventory: Array
    flow: Array
    electricity_usd: float
    wear_usd: float
    failure: SolveStatus | None

    @property
    def total_usd(self) -> float:
        return self.electricity_usd + self.wear_usd


def pump_run(prices: Array, demand: Array, *, economic: bool) -> PumpRun:
    """Replan to a common closing inventory with known USD/kWh and m³/h schedules."""
    check("prices", prices, None)
    check("demand", demand, len(prices))
    if np.any(demand < 0):
        raise ValueError("expected nonnegative withdrawals")
    if type(economic) is not bool:
        raise ValueError("economic must be boolean")
    controller = LinearMPC(deadline_seconds=2.0)
    initial = np.array([2.0])
    plant = LinearPlant(TANK, initial)
    inventory = [initial[0]]
    flow: list[float] = []
    previous = np.ones(1)
    failure = None
    for k in range(len(prices)):
        n = len(prices) - k
        cost = (
            QuadraticCost(
                0 * ONE,
                WEAR * HOURS * ONE,
                0 * ONE,
                input_prices=(HOURS * ENERGY_PER_VOLUME * prices[k:])[:, None],
            )
            if economic
            else QuadraticCost(ONE, 0.1 * ONE, ONE)
        )
        problem = HorizonProblem(
            model=TANK,
            model_version="pump-v1",
            cost=cost,
            t0=plant.time,
            x0=plant.state,
            x_ref=np.full((n + 1, 1), 2.0),
            u_ref=np.zeros((n, 1)),
            previous=previous,
            W=demand[k:, None],
            state_bounds=Box(np.array([0.5]), np.array([3.5])),
            terminal_bounds=Box(initial, initial),
            input_bounds=Box(np.zeros(1), np.array([2.0])),
            change_bounds=Box(np.array([-1.0]), np.ones(1)),
        )
        plan = controller.solve(problem)
        action = plan.action
        if action is None:
            failure = plan.status
            break
        inventory.append(plant.step(action, w=demand[k : k + 1])[0])
        flow.append(float(action[0]))
        previous = action
    u = np.array(flow)
    return PumpRun(
        np.array(inventory),
        u,
        float(HOURS * ENERGY_PER_VOLUME * (prices[: len(u)] @ u)),
        float(HOURS * WEAR * (u @ u)),
        failure,
    )
