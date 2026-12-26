# Phase 11 · Offline tuning on a fixed simulation budget

## Two optimization problems

At each MPC decision, OSQP minimizes the horizon cost over a sequence of
controls. Only the first accepted input reaches the simulated plant. Outside
that loop, a trial fixes three controller parameters for a whole panel of
disturbance paths. The tuning objective uses the same physical score for every
candidate, independent of the controller's internal weights.

For the normalized [example](../src/robotorchan_mpc/tuning_example.py),
$x_{k+1}=0.85x_k+0.4u_k+w_k$, $x_0=0.35$, $u_{-1}=0$. Samples are one second
apart. The controller observes the exact current state. It receives no future
disturbances. Hard limits are $|x|,|u|\le1$ and $|\Delta u|\le0.45$.
The reference is 0.95, input reference zero, $R=1$, $Q=P=$ the chosen ratio.
The [box tube](phase7.md) uses gain −1 and the chosen disturbance radius to
tighten predicted state, input and change limits. The plant receives the first
nominal action at each replan. An accepted plan still needs evaluation under
realized disturbances.

With $T_i$ applied actions on path $i$, the minimized trial score is

$$
J=\frac1M\sum_{i=1}^M\left[
\sum_{k=0}^{T_i-1}\big((x_{k+1}-0.95)^2+0.04u_k^2+0.08(\Delta u_k)^2\big)
+10\,\mathbf{1}_{\mathrm{failure},i}\right].
$$

Score each applied step once, including a violating step. Stop a path on
solver rejection, timeout or realized state violation. Keep its partial cost,
add the specified penalty and run every remaining path. No fallback is used.
A failed trial spends one evaluation and contributes to the GP fit. Selection
excludes every trial with any failed episode regardless of its score.

## Search and API

Install the [pinned CPU integration](../README.md#development-checks-and-phase-1-probes)
and the qp extra for the example. Public tuning names are in
`robotorchan_mpc.tuning`.

- `Settings(ratio, horizon, radius)` accepts Q/R in [0.1, 100], an integer
  horizon 2 through 6, and a disturbance radius in [0, 0.18].
  `features()` maps log10 ratio, ordinal horizon and radius to the unit cube.
- `compare(manual, evaluate, *, seed, failure_penalty, pool_size=128)` returns
  manual, random and Bayesian `Search` results. Supply at least four distinct
  settings in a tuple and a deterministic callback from settings to a tuple
  of `Episode(cost, failure=None)`. Use a nonnegative finite accrued cost and
  a descriptive string for failure. A positive penalty is charged per failed
  episode. The callback owns simulation resets and must return the same
  scenarios in the same order. Panel size is checked. Programming errors
  propagate. Keep held-out data outside the callback.
- `Search.trials` preserves order, settings, individual outcomes, score and
  failure flag. `Search.best` returns the earliest lowest-cost eligible trial,
  or None when all trials failed.
- `robotorchan_mpc.tuning_example.evaluate_panel(settings, paths, deadline_seconds=2.0)`
  accepts a CPU NumPy float64 matrix with one disturbance path per row and a
  keyword-only per-solve deadline in seconds. `MANUAL` supplies eight preset
  designs. See the [tests](../tests/test_tuning.py) for independent score
  calculations, ordering, timeout, budget, rejection and reproducibility checks.

The manual list length sets the budget. Random search evaluates a prefix of
the seeded pool drawn independently and uniformly in log ratio, integer
horizon and radius. Bayesian search spends three evaluations on the same
initial designs, then chooses one remaining point at a time. Each step fits
`robotorchan.models.SingleTaskGP` to negative penalized scores with fixed
noise variance $10^{-5}\max(1,\mathrm{Var}(J))$ for numerical regularization.
BoTorch's `LogExpectedImprovement` targets improvement over the highest observed
negative score. `optimize_acqf_discrete` enumerates the remaining finite pool,
preserving the integer coordinate without rounding or repeat evaluations.
Both continuous parameters are restricted to the sampled choices for this
campaign. The budget counts candidates, so wall time and solver calls can
differ across methods.

## Independent evaluation

The [notebook](../examples/phase11.ipynb) uses five eight-step tuning paths
(seed 111), search seed 112 and 24 new paths (seed 113) generated after
selection. Disturbances are independent uniform draws in [−0.1, 0.1].
The same paths and two-second solve deadline apply across methods.

| Method | Failed tuning trials / 8 | Selected Q/R, N, radius | Tuning score | Test score | Failed test paths / 24 |
|---|---:|---|---:|---:|---:|
| Manual | 4 | 100, 6, 0.10000 | 0.46614 | 0.46292 | 0 |
| Random | 1 | 88.9481, 2, 0.13767 | 0.50345 | 0.49322 | 0 |
| Bayesian | 1 | 8.5773, 2, 0.09755 | 0.46731 | 0.87566 | 1 |

On the first test path, the sixth Bayesian action led to a predicted state
of 0.902048. The disturbance 0.099771 exceeded the selected radius and
produced 1.001819. The resulting penalty alone contributes 10/24 to the
reported mean. The example retained the original selection.

Approximate paired 95% Student intervals for mean test score differences
relative to manual were [0.02473, 0.03586] for random and [−0.44698, 1.27246]
for Bayesian search. These intervals condition on one search and assume
independent paths with approximately normal sample means. A single violation
makes the latter interval particularly uncertain. This small study cannot
establish a general ranking or constraint guarantee.
