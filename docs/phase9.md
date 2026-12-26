# Phase 9 · Adaptive residual dynamics

## Predict before learning

At decision $k$, freeze the version and model together. For scalar state $x$,
known applied input $u$ and fixed discrete matrices $A,B$, predict

$$
x_{k+1}=A x_k+B u_k+g(z_k)+e_k,\qquad z_k=[x_k,u_k].
$$

The controller uses the latent GP mean. After observing the next state, compute
$y_k=x_{k+1}-A x_k-B u_k$. Under independent zero-mean Gaussian target noise
of variance $r$, the predictive innovation is

$$
s_k=\frac{y_k-\mu_{k}(z_k)}{\sqrt{v_{k}(z_k)+r}}.
$$

Here $v$ is latent variance before learning from this transition. Uncertain features
can reduce the drift score for a given absolute error. The model assumes accurate
state observations. Substituting filtered estimates can correlate errors across
steps and introduces input uncertainty that this update ignores.

Reject extreme absolute scores. For other samples, upstream two-sided CUSUM
computes $C^\pm=\max(0,C^\pm_{old}\pm s_k-0.5)$. When either crosses the
drift threshold, discount old likelihood information for this update and reset
both accumulators upon publication. Otherwise retain all previous information.
The streaming approximation keeps a fixed kernel and inducing basis. With
forgetting factor $f$, it scales the old posterior-to-prior log density ratio
by $f$ before adding new likelihood information. Repeated extreme changes can
be rejected indefinitely. Thresholds need calibration for each application.

## API and ownership

Install the [pinned integration](../README.md#development-checks-and-phase-1-probes).
Import `AdaptiveResidual` and `UpdateResult` from `robotorchan_mpc.adaptation`.

- `AdaptiveResidual(baseline, model, domain, *, name, budget_seconds, drift_threshold=3.0, outlier_threshold=10.0, forgetting=0.1)` takes a scalar
  `LinearDynamics` without E, an evaluated CPU float64
  `robotorchan.models.temporal.StreamingVariationalGP` trained on residuals
  and a feature `Box`. Use a distinct name for each lineage. The constructor
  copies the model. Budgets and thresholds must be positive, forgetting in [0, 1).
- `version, dynamics = learner.snapshot()` returns a lineage/revision string
  starting at revision zero and a mean-only `NonlinearDynamics` with derivatives.
  Pass both to a fresh `HorizonProblem` as `model_version` and `model`.
  Only apply an accepted plan in simulation.
- `learner.observe(step, x, applied, next_x)` takes strictly increasing
  nonnegative transition indices and finite NumPy float64 vectors of lengths
  1, nu and 1. Use the actual applied action. Skip missing observations.
  The caller must wait for both endpoints. Out-of-order replay is unsupported.
  Malformed data and out-of-domain features raise before consuming the index.
- `UpdateResult` reports status, resulting version, elapsed seconds and
  pre-update innovation when available. Only `updated` and `forgot` publish.
  `outlier`, `numerical_failure` and `timeout` consume the sample while
  preserving published model and detector. Check status before interpreting scores.

Use one sequential owner. Never update inside an objective evaluation.
The adapter uses public `predictive_residuals`, `CUSUMState.update` and
`StreamingVariationalGP.append_observations` directly so the outlier gate can
run before mutation and no state coordinate is treated as a timestamp.
The candidate is a deep copy. Old solve snapshots keep their original model.
The monotonic timer covers validation, scoring, copying, assimilation and a finite
posterior check at the sample. It rejects late publication without interrupting
work. This local check gives no generalization, stability or real-time guarantee.

## Reproduce the comparison

In `robotorchan_mpc.adaptation_example`, `regulator(budget_seconds=1.0)`
uses one inducing location at zero, a Gaussian RBF length scale of 3,
noise variance 0.0009 and ten zero residual readings. The variational model
initializes the basis with seed 39. Streaming conditioning performs calibration.
`simulate(disturbances, adaptive=True)` returns a trace including the initial
state, applied inputs, decision versions, update results and first failure.
The [notebook](../examples/phase9.ipynb) runs both policies on common paths.
The dimensionless plant has $A=0.8$, $B=0.5$, one-second steps and an added
load of 0.18 starting at transition 3. Both use horizon two, stage weights
1 and 0.1, terminal weight 1, unit state and input limits and input change
limit 0.6. Solve deadlines are five seconds. No fallback is used.

[Tests](../tests/test_adaptation.py) compare near-basis innovation to the
scalar Gaussian precision calculation, exercise cumulative drift, check old
snapshots after publication and verify rejection under a sub-clock budget.
