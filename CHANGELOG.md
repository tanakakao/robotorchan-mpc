# Changelog

## 0.1.0

Initial research release under the [BSD-3-Clause license](LICENSE).

- Added a paired OSQP, SciPy SLSQP and clipped LQR benchmark, notebook replay, local documentation checks and separate wheel and source archive tests. Expanded GP CI to Python 3.11–3.13.

- Added a stateful DC motor, seeded sensor timing and a closed-loop replay with load changes, bias, dropout and actuator faults.

- Added finite-action information-aware MPC, online Gaussian gain updates and a matched comparison of learning, prediction and cumulative control costs.

- Added optional anomaly monitoring, event recovery, explicit fallback validation and a motor diagnostic replay covering false alarms and unavailable readings.

- Added offline manual, random and Bayesian MPC tuning with equal trial budgets, explicit failure accounting and an independent simulation comparison.

- Added time-varying linear prices and terminal bounds to linear and nonlinear MPC, plus a matched pump scheduling example with electricity and wear accounting.

- Added versioned streaming GP updates with drift detection, outlier and time-budget rejection and a matched fixed versus adaptive MPC example.

- Added optional Gaussian state estimation for linear dynamics with missing and delayed sensor channels, plus a position-only MPC example.

- Added finite-horizon feedback tubes for linear MPC, Gaussian risk allocation, bounded and sampled disturbance envelopes, and held-out trajectory violation intervals.

- Added mapped GP residuals for physical transitions, a calibrated two-tank example and matched prediction and control checks.

- Added optional exact and variational GP mean dynamics, a SciPy adapter, correlated first-order trajectory covariance and a closed-loop notebook.

- Added differentiable discrete nonlinear models and a SciPy single-shooting controller with state, input and input-change constraints, soft state bands and a thermal example.

- Added optional OSQP linear MPC with reference tracking, hard rate limits, soft state bands, shifted warm starts, deadline rejection and a closed-loop example.

- Added fixed-step linear prediction, zero-order-hold discretization and explicit stateful plant simulation.
- Added quadratic tracking and input-change costs, hard box constraints, a controller protocol and independent checks for candidate plans.

- Added a src-layout research package, optional OSQP reference problem and separately pinned GP fit and gradient example.
- Added numerical tests, Linux/Windows CI definitions, a notebook and the Phase 1 backend audit.
