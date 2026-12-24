# Phase completion gates

All phases: implementation committed in a coherent branch/PR where available; relevant local tests, Ruff check/format, documented commands and actual results; numerical reference or justified independent check; public API/README/Guide/Notebook updates as appropriate; CI status and unresolved issues explicit. CI green alone is insufficient. If tools, dependencies or remote writes unavailable, report partial status rather than claim completion. Do not set a phase complete before its required evidence exists.

| Phase | Required evidence |
|---|---|
| 1 | Pin upstream versions/commits; verify license and dependency matrix; run constrained QP reference and fitted GP posterior/gradient probe; backend decision with rejected options; minimal install/CI bootstrap |
| 2 | Analytic linear rollout and discretization reference; cost/constraint/indexing tests; invalid inputs rejected; plant/controller separation |
| 3 | LQR comparison in unconstrained case with matching terminal conditions; independent constrained QP reference; rate/soft constraints, infeasible case and warm start; closed-loop baseline |
| 4 | Nonlinear benchmark, finite-difference gradient checks, independent reference formulation where practical; constraint residuals and failure status |
| 5 | GP adapter tests for supported models, gradients/transforms, one/multi-step accuracy and uncertainty; coherent path semantics tested or explicitly limited; closed-loop comparison |
| 6 | Nominal/GP/hybrid with identical data and scenarios; calibration and unit checks; verify any claimed physical invariants |
| 7 | Analytic Gaussian chance constraint check; applicable robust construction assumptions; held-out scenario violations with confidence intervals; no false guarantees |
| 8 | KF/EKF/other selected estimator compared with independent reference; partial observation/missingness, belief propagation and no future leakage; MHE scope decision |
| 9 | Changed dynamics comparison vs fixed model; update rejection/versioning and time-budget tests |
| 10 | Matched tracking/economic control comparison with costs, constraints and units documented |
| 11 | Equal-budget manual/random/BO tuning with independent test scenarios, mixed parameters and failed trials counted |
| 12 | Fault/false-positive/abstention/delay/missing sensor replay, explicit safe-policy boundary and fallback tests |
| 13 | Matched information-aware vs nominal control; prediction/learning and cumulative cost metrics; approximation and safety assumptions |
| 14 | Reproducible stateful virtual plant closed loop with controls, time, sensors and faults; twin capability audit and separate upstream PR if needed |
| 15 | Benchmark provenance and cross-library comparison; package wheel/sdist and clean install; supported OS/Python tests; doc/API/links audit; unresolved limitations and release approval |

## Reporting template
- Phase and scope:
- Commit/PR and base SHA:
- Implemented features / deliberately deferred features:
- Numerical evidence and commands/results:
- Lint, format, tests, CI status:
- Docs and example execution status:
- Limitations, blockers, dependency/version decisions:
- Gate verdict (not started / in progress / blocked / ready for review / complete):
- Next action:
