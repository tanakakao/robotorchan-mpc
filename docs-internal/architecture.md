# Architecture (proposed)

Independent package `src/robotorchan_mpc`. Create modules incrementally, not a tree of empty packages. Use direct constructors and small protocols for actual semantic boundaries.

| Module | Responsibility |
|---|---|
| dynamics | discrete transition, linear and nonlinear plant models, GP/physical adapters |
| prediction | nominal and probabilistic rollouts |
| costs, constraints | finite-horizon objective and feasible set, units, soft constraints |
| controllers | receding-horizon problem construction, result validation, warm start |
| solvers | backend-specific QP/NLP construction and termination mapping |
| estimation | belief/state update from available observations |
| uncertainty | process disturbances, model uncertainty, chance/robust constraints |
| adaptation | model update orchestration/versioning |
| tuning | BO of controller parameters in outer experimental loop |
| monitoring | observation quality, fault/abstention signal, control mode policy |
| simulation | stateful plant, explicit clock, reset/step, seeded disturbance |
| integrations | optional upstream adapters; avoid importing extras on base import |
| evaluation, visualization | closed-loop metrics, plots and reproducible reports |

## Boundary contracts
- Dynamics step takes state, control, time/step duration and declared exogenous data. Prediction rollout is pure relative to a frozen model snapshot; plant step advances simulated state. No implicit actuation in solve().
- Controller solves against state estimate or belief, reference, previous input (for rate constraints), and a model version. Plan result is separate from applied action. Controller does not train a model during solver objective evaluations.
- Solver accepts explicit problem data and returns status, candidate, residuals, objective, iterations and timing. Controller independently validates feasibility. Failed result has no default action; separately validated fallback policy may supply an action with provenance. Hold-last-input is not universally feasible or safe.
- Simulation logs planned/applied actions separately, measurements with acquisition and availability times, plant state (for evaluation only), model version, solver diagnostics, disturbances and seed.
- GP adapter consumes fitted upstream model through public posterior; explicit state/control feature map, next-state versus delta target, transforms, output ordering, covariance and observation-noise policy. Torch path preserves autodiff; SciPy bridge explicitly converts only at solver boundary. CasADi/acados paths restricted to validated representable models.
- Monitor signal includes decision, abstention/support, timestamp and event state; never interpret rank p-value as failure probability. Policy owns mode transitions, hysteresis and recovery. Twin adapter must prove controlled stateful evolution; do not stitch fixed-speed responses as if exact transient dynamics.

## Dependencies and packaging
Phase 1 selects exact constraints after probes. Candidate base NumPy/SciPy with OSQP optional or core depending on validated availability. Optional groups: gp, symbolic, visualization, dev; acados/anomaly/twin only when integration exists. Use Hatchling or other justified standard backend. Pin related repos by immutable commit for CI if unpublished, document install method. Avoid local absolute paths or credentials. Windows/Linux CPU, Python 3.11–3.13 target. License BSD-3-Clause proposed; owner confirmation before adding license grant. No reverse dependency from upstream core. Separate heavyweight integration and benchmark jobs from required fast CI.
