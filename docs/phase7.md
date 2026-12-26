# Phase 7 · Linear feedback tubes and trajectory risk

Install the [qp extra](../README.md#linear-mpc). The [notebook](../examples/phase7.ipynb) compares fixed-horizon policies. Import FeedbackTube, gaussian_margin and evaluate_scenarios from `robotorchan_mpc.uncertainty`.

## Using a tube

For a [linear problem](phase3.md) p with a known initial state and horizon N, the following adds a bounded error policy. Here K has shape (nu, nx) and radius has shape (nx,). All array inputs are finite NumPy float64.

```python
from dataclasses import replace

from robotorchan_mpc.linear_mpc import LinearMPC
from robotorchan_mpc.uncertainty import FeedbackTube, evaluate_scenarios

tube = FeedbackTube(K, "box", radius)
problem = replace(p, tube=tube)
plan = LinearMPC().solve(problem)
if plan.action is not None:
    report = evaluate_scenarios(plan, held_out, confidence=0.95)
```

The solver optimizes the nominal cost, including any soft-band penalties on nominal states only. All original hard bounds remain in force. Problem construction derives `problem.margins` from the model and horizon. The arrays state, control and optional change have the same shapes as X, U and ΔU. Margins shrink each lower and upper face inward. PlanResult reports signed residuals **including** those margins and withholds action on failure. An empty tightened box gives INFEASIBLE. With tube omitted the original formulation is unchanged. NonlinearMPC rejects tubes.

## Assumptions and response maps

At each sample the simulated state is observed exactly. Use the supplied fixed gain with a plus sign. Let X and U be the planned nominal trajectories. Known forcing E W[k] is included in both real and nominal transitions. There is an additional additive disturbance d[k] in **state units per step**, after any disturbance input matrix.

    e[k] = x[k] − X[k]
    u[k] = U[k] + K e[k]
    e[0] = 0
    e[k+1] = (A + B K) e[k] + d[k]

The first input is the nominal proposal because the initial estimate is exact. For a fixed plan the remaining controls require the feedback correction. Replanning from an updated state changes the policy. There is no actuator saturation, fallback, model mismatch beyond d, or state estimation error in this calculation.

Stack the disturbances in time-major order into D of length N nx. With E[k] selecting d[k], compute T[0] = 0 and T[k+1] = (A + B K) T[k] + E[k]. Then T[k] D is the state deviation. The input deviation map is H[k] = K T[k]. Input changes use H[k] − H[k−1] with H[−1] = 0 because the previous applied input is fixed. This difference retains correlation between consecutive corrections. The terminal state is included. Dense response maps are intended for modest horizons.

## Design choices

`FeedbackTube(gain, kind, data, risk=None)` supports three models. Let a be a row of a response map.

- **box** takes nonnegative per-step radii r, shape (nx,). The exact support of the Cartesian product disturbance box is |a|ᵀ tile(r, N). The finite-horizon tube starts at zero. The separate `tube.invariant_box(model, radius)` test checks |A + B K| radius + r ≤ radius componentwise. This is an error-set test only. No terminal nominal set, recursive feasibility or closed-loop stability is established.
- **gaussian** takes a symmetric positive semidefinite joint covariance Σ of shape (N nx, N nx), including any temporal dependence. D must be centered and jointly Gaussian, conditional on information at planning time. For one side of a linear bound the exact offset is `gaussian_margin(a, covariance, epsilon)` = Φ⁻¹(1 − ε) √(aᵀ Σ a) for 0 < ε < 1. This follows by standardizing the scalar Gaussian projection. Zero variance gives zero offset. A singular covariance is allowed. Negative eigenvalues beyond 100 times dimension times float64 epsilon times the largest absolute entry are rejected. Tiny negative projected variances from roundoff are treated as zero.
- **scenarios** takes complete design paths with shape (S, N, nx). The symmetric margin is max over paths of |aᵀ D|. It covers each supplied path and its negative, potentially conservatively. There is no assumption that these paths cover the population.

For Gaussian design specify 0 < risk < 1. Let m = N (nx + nu) plus N nu when change limits exist. Allocate ε = risk / (2m) per one-sided bound, exposed as margins.tail_probability. The count includes deterministic input rows conservatively. A union bound controls the probability of any hard violation during this one horizon under the stated model, exact arithmetic and execution of the specified feedback policy. Individual scalar quantiles alone do not imply that result. Numerical tolerances, replanning and estimated covariance require separate analysis. In particular the first-order GP trajectory covariance from Phase 5 is not a covariance of additive disturbances.

## Held-out evaluation

`evaluate_scenarios(plan, disturbances, *, confidence=0.95)` accepts a checked linear plan and independent evaluation paths of shape (S, N, nx). It replays the physical model with feedback, or with open-loop inputs for a nominal plan. It checks original hard bounds including input changes against the actual previous input. Each path with any violation beyond plan.atol counts once. ViolationReport contains violations, total, rate and a two-sided Clopper–Pearson interval. The binomial interpretation requires independent identically distributed paths and a fixed policy chosen without those samples. Dependence within a path is allowed. A rejected plan cannot be evaluated and must be reported separately.

The [tests](../tests/test_uncertainty.py) check a scalar quantile, perfect temporal correlation, all eight vertices of a three-step disturbance box, coupled dynamics, rate limits, infeasibility and a zero-failure interval. The notebook uses common Gaussian evaluation paths for all methods. Those draws can exceed the bounded design radius, so that row is a stress test. Its open-loop baseline differs in both tightening and feedback. The reported nominal objective excludes realized disturbance costs.
