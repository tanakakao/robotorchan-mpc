# robotorchan-mpc

Learning-based model predictive control and Bayesian control optimization.

**Version 0.1.0** · [BSD-3-Clause](LICENSE)

Solve linear and nonlinear tracking problems, combine calibrated physics with learned GP corrections and tighten linear plans under additive disturbances. Fallback requires an explicit, checked application policy. Research and simulation only.

## Reproducing the comparisons

Install the qp extra and run `python -m robotorchan_mpc.benchmark`. The [benchmark guide](docs/phase15.md) explains the matched simulation conditions, score intervals and failure counts. See the [example](examples/phase15.ipynb) and [release audit](docs-internal/phase15-audit.md).

## Virtual motor and sensor replay

Use `VirtualMotor` from `robotorchan_mpc.virtual_motor` with the base install. The [motor guide](docs/phase14.md) covers sampling, delivery, drive telemetry and faults. The [closed-loop notebook](examples/phase14.ipynb) requires the qp extra and pinned CPU integration.

## Information-aware MPC

With the [pinned CPU integration](#development-checks-and-phase-1-probes), use `InformationMPC` from `robotorchan_mpc.information` to price learning about uncertain input gains. See the [objective, API and assumptions](docs/phase13.md) and [paired identification notebook](examples/phase13.ipynb).

## Monitoring and fallback

Install the qp extra and `requirements-anomaly.txt` to run the [motor sensor replay](examples/phase12.ipynb). The [monitoring guide](docs/phase12.md) covers rank calibration, event recovery, abstention and validation of a named fallback sequence. A blocked decision provides no action.

## Offline controller tuning

With the [pinned CPU integration](#development-checks-and-phase-1-probes) and qp extra, compare manual, random and Bayesian searches over Q/R, prediction horizon and disturbance radius. See the [tuning API and scoring rules](docs/phase11.md) and [matched simulation notebook](examples/phase11.ipynb).

## Economic MPC

Set `state_prices` or `input_prices` on `QuadraticCost` to price absolute trajectories. Use `terminal_bounds` on `HorizonProblem` for a closing inventory requirement. See the [economic objective and API](docs/phase10.md) and [time-of-use pump comparison](examples/phase10.ipynb) with the qp extra.

## Adaptive MPC

With the [pinned integration](#development-checks-and-phase-1-probes), use `AdaptiveResidual` from `robotorchan_mpc.adaptation` to update a scalar GP residual between decisions. Each solve keeps a fixed model version. The [guide](docs/phase9.md) explains drift detection and update rejection. The [notebook](examples/phase9.ipynb) compares fixed and adaptive control after a load change.

## State estimation for linear MPC

With the [pinned robotorchan dependencies](#development-checks-and-phase-1-probes), use `estimate_state` from `robotorchan_mpc.estimation` to reconstruct the current Gaussian belief from applied inputs and partial sensor data. Arrival steps control when delayed samples enter the estimate. Pass the mean to nominal MPC as `x0`.

See the [filter assumptions and API](docs/phase8.md) and [position feedback notebook](examples/phase8.ipynb). The notebook also requires the qp extra.

## Robust and stochastic linear MPC

Install the qp extra. Pass a `FeedbackTube` from `robotorchan_mpc.uncertainty` as `tube=` on a linear HorizonProblem. LinearMPC tightens state, input and input-change bounds. Use independent paths with `evaluate_scenarios` to measure trajectory violations.

See the [feedback assumptions and API](docs/phase7.md) and [held-out scenario notebook](examples/phase7.ipynb).

## Physical dynamics and GP residuals

With the [pinned GP dependencies](#development-checks-and-phase-1-probes) installed, try `from robotorchan_mpc.tank_example import fit_tanks` and `models = fit_tanks()`. Compare `models.physical`, `models.gp` and `models.hybrid` on the same two-tank system. For nominal MPC, pass `models.hybrid.as_nonlinear()` to HorizonProblem.

See the [calibration and residual model guide](docs/phase6.md) and [matched prediction notebook](examples/phase6.ipynb).

## GP dynamics

Follow the [pinned GP installation instructions](#development-checks-and-phase-1-probes) below. Import `GPDynamics` from `robotorchan_mpc.gp_dynamics`. Its `as_nonlinear()` method connects the fitted mean to the SciPy controller. Use `linearized_rollout` separately to inspect approximate joint uncertainty.

See the [GP guide and API](docs/phase5.md) and [closed-loop comparison notebook](examples/phase5.ipynb).

## Nonlinear MPC

Install the base package with `python -m pip install -e .`. Supply a discrete transition and its state and input Jacobians to `robotorchan_mpc.NonlinearDynamics`. Use it in a HorizonProblem, then call `NonlinearMPC().solve(problem)` from `robotorchan_mpc.nonlinear_mpc`. Inspect the returned action before taking any simulation step. Successful local optimization gives no global optimality guarantee.

See the [shooting derivation and API](docs/phase4.md) and [thermal tracking notebook](examples/phase4.ipynb).

## Linear MPC

Install with `python -m pip install -e ".[qp]"`. Import `LinearMPC` from `robotorchan_mpc.linear_mpc` and call `plan = LinearMPC().solve(problem)` on a HorizonProblem. Check `plan.action` before explicitly advancing the simulator. A rejected plan gives no input.

See the [QP derivation and API](docs/phase3.md) and [closed-loop notebook](examples/phase3.ipynb).

This independent extension is intended to combine conventional MPC with Gaussian processes, physical models, uncertainty quantification, adaptive learning and Bayesian controller tuning. Related projects: [robotorchan](https://github.com/tanakakao/robotorchan), [robotorchan-anomaly](https://github.com/tanakakao/robotorchan-anomaly), [robotorchan-twin](https://github.com/tanakakao/robotorchan-twin).

## Run from a checkout

Use a fresh CPU environment (Python 3.11–3.13). The base install, `python -m pip install .`, needs only NumPy and SciPy. From the repository root, try the following with the base package installed.

```python
import numpy as np

from robotorchan_mpc import LinearDynamics

model = LinearDynamics.from_continuous(
    np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0], [1.0]]), dt=0.5
)
print(model.rollout(np.zeros(2), np.ones((2, 1))))
# Position and speed at 0, 0.5 and 1 seconds end at [0.5, 1.0].
```

See the [Phase 2 theory, guide and API](docs/phase2.md) and [notebook](examples/phase2.ipynb) for an analytic optimum, two rejection cases and an explicit simulation step.

## Development checks and Phase 1 probes

Install the QP and development extras for the fast checks.

```sh
python -m pip install -e ".[qp,dev]" -r requirements-anomaly.txt
python -m robotorchan_mpc.qp_probe
python -m pytest -q -m "not gp"
ruff check .
ruff format --check .
python -m build
```

The two-step integrator should give inputs near −0.5 and −0.25 with objective 0.3125. To also fit the independent GP example, install the CPU wheel first and then the pinned integration (requires Git and GitHub access).

```sh
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-gp.txt
python -m pip check
python -m robotorchan_mpc.gp_probe
python -m pytest -q
```

See the [derivations, guide and API](docs/phase1.md), [backend and dependency audit](docs-internal/phase1-audit.md) and [executable notebook](examples/phase1.ipynb). For the notebook, install `jupyterlab` in the same environment and open it with `jupyter lab examples/phase1.ipynb`.

Research and simulation only. A successful probe gives no stability, safety, feasibility over future solves or real-time guarantee.

## Development

- [Development plan](docs-internal/development-plan.md)
- [Architecture](docs-internal/architecture.md)
- [Numerical contracts](docs-internal/numerical-contracts.md)
- [Phase acceptance criteria](docs-internal/phase-completion-criteria.md)
- [Implementation status](docs-internal/implementation-status.md)
- [Agent instructions](AGENTS.md)
