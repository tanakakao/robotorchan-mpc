# Development plan — robotorchan-mpc

Baseline: 2026-12-24. Target repository tanakakao/robotorchan-mpc; distribution robotorchan-mpc; import robotorchan_mpc. Proposed initial release v0.1.0, BSD-3-Clause subject to confirmation. Independent extension, research/simulation only. No implementation is implied by this plan.

## Audit baseline
The earlier audit inspected main-branch public exports and package metadata, not every implementation or runtime contract. Re-pin exact upstream commits and execute integration probes in Phase 1. robotorchan 0.1.0 metadata specified Python >=3.11, torch >=2.4,<2.16, botorch >=0.18.1,<0.19. Public exports included temporal (85), models.temporal (27), physics (104), uq (16), sensitivity (15) and visualization (137). These counts are historical observations, not acceptance thresholds.

| Reusable upstream API | Candidate role | Verification needed |
|---|---|---|
| SingleTaskGP, ModelListGP, GPStateSpaceModel | dynamics | feature/output ordering, posterior, gradients, multi-output dependence |
| recursive_forecast, StateSpaceMaternGP | forecasting | control-conditioned rollout, state semantics |
| StreamingVariationalGP, adaptive_streaming_update | adaptation | mutable state, snapshot/version, update timing |
| PhysicalTransition, PhysicalLinearDynamics, PhysicalTrajectory, physical_rollout | physical dynamics | discrete vs continuous, units, controls |
| GaussianCalibration, sequential_discrepancy_update | calibration/residual learning | posterior and model update semantics |
| kalman_filter, extended_kalman_filter, ensemble_assimilation, bootstrap_particle_filter | estimation | process vs observation noise, partial observations |
| propagate_uncertainty, threshold_probability, FunctionalVarianceReduction | risk/information | trajectory correlation, sampling contract |
| optimize_acqf and experiment design acquisitions | outer-loop tuning/learning | no direct substitution for MPC solver |

anomaly v0.2.0 exposes calibrated scores, abstention and event tracking; scores/p-values are not fault probabilities. twin v0.1.0 provides fixed-speed ROSS vibration simulations, virtual sensors and fault injection; a stateful controlled plant step is not established by that API. Use a simple controlled motor model first; add a separate upstream twin change if necessary. Avoid mandatory dependency on either package.

## Research and backend selection
Evaluate OSQP (QP), SciPy (reference nonlinear optimization), CasADi/do-mpc (symbolic NLP and comparison), acados (optional real-time-oriented backend) and safe-control-gym (research comparison). Do not assume platform compatibility or convert Torch models into symbolic functions automatically. Record licenses, installation on Windows/Linux, reproducible reference problems, API/gradient constraints and measured runtime. Start from OSQP official MPC example (https://osqp.org/docs/examples/mpc.html), do-mpc (https://www.do-mpc.com/), acados (https://docs.acados.org/), CasADi (https://web.casadi.org/), Hewing, Kabzan & Zeilinger, Cautious Model Predictive Control using Gaussian Process Regression (https://arxiv.org/abs/1705.10702). Verify bibliographic details and additional literature before citing; distinguish primary evidence from design proposals.

## Scope and phases
| Phase | Deliverable |
|---|---|
| 1 | Research, upstream API/runtime audit, compatibility probes, minimal QP/GP proof of concept, package/CI skeleton, backend decision |
| 2 | Dynamics, cost, constraints, result and plant/controller contracts; discrete time and tested discretization |
| 3 | Linear MPC, QP, tracking, rate constraints, soft constraints, warm start, failure handling |
| 4 | Nonlinear MPC, shooting, derivatives, constrained reference solver; symbolic integration if justified |
| 5 | GP dynamics, mean and uncertainty rollouts, exact/variational adapters, multivariate semantics |
| 6 | Physical nominal + GP discrepancy, calibration, physical invariants, fair baselines |
| 7 | Robust and stochastic MPC: tightening, tube for applicable linear case, Gaussian chance constraints, scenarios, risk |
| 8 | Estimation/assimilation, partial observations, missing/delayed data, MHE candidate |
| 9 | Adaptive MPC, online GP updates, drift and rejection, versioned models |
| 10 | Economic MPC and process objectives |
| 11 | Outer-loop BO tuning: Q/R, horizon, margins, mixed domains, budget and holdout |
| 12 | Monitoring, anomaly integration, explicit degraded/fallback mode, fault scenarios |
| 13 | Information-aware MPC and approximate dual control; distinguish from exact Bayes-optimal control |
| 14 | Stateful virtual plant and optional twin integration, sensor timing, fault replay |
| 15 | Cross-library benchmarks, documentation, API/packaging audit, release readiness |

Each phase includes implementation, numerical verification, theory/guide/API documentation and representative example. Phase 1 may revise scope with explicit justification. Optional backends and research extensions may be deferred only with a documented decision, not silently omitted. Prioritize correct reference paths over breadth.

## Benchmark portfolio
Double integrator, mass-spring-damper, thermal system, inverted pendulum, coupled tanks, CSTR/thermal process, motor/rotor. Compare PID/LQR (when applicable), linear/nonlinear nominal MPC, mean-only and cautious GP-MPC, physics-only/GP-only/hybrid, fixed/adaptive, manual/random/BO tuning and information-aware control. Use matched initial conditions, disturbance realizations, information sets, constraints and budgets. Metrics: RMSE, IAE/ISE/ITAE, settling/overshoot, input effort/rate, economic cost, violation frequency/magnitude/duration, prediction NLPD/CRPS/coverage where defined, solve latency p50/p95/p99, deadline failures, fallback use, learning curves. Report distribution and uncertainty, seeds, dependencies and hardware. Keep training/tuning/test scenarios separated.

## Documentation roadmap
Theory topics: state-space, LQR, MPC, QP, NLP, GP dynamics, uncertainty rollout, physics-informed control, robust/stochastic control, estimation, adaptation, economic MPC, BO tuning, fault tolerance, information-aware control, digital twin. Pair implemented theory with actual Guide, API and Notebook; avoid empty chapter stubs and invented API examples. Update coverage as implementation grows.
