# Phase 13 · Information-aware MPC

## A control move also identifies the plant

Suppose a scalar state has a known transition coefficient $A$, known forcing
$Ew_k$ when present and an unknown constant vector of input gains $b$. With
exact state readings, the residual from an applied move is

$$
y_k=x_{k+1}-Ax_k-Ew_k=u_k^T b+e_k,\qquad e_k\sim N(0,r).
$$

Assume independent process errors with known variance $r>0$. For a Gaussian
gain belief with mean $m$ and positive definite covariance $P$, a fixed
sequence of row inputs $U$ yields posterior precision
$P^{-1}+U^TU/r$. Subtracting the posterior Gaussian entropy from the prior
entropy gives the joint information in nats,

$$
I(U)=\tfrac12\log\det(I+UPU^T/r).
$$

The same gain affects every observation. Adding separate prior-based
information values would overcount repeated probes. The controller uses
the public robotorchan `qGaussianParameterInformationGain` with sensitivity
$U$ and conditional noise covariance $rI$.

For each feasible sequence, minimize

$$
J_{physical}(U;m)-\lambda [I(U_{0:1})+I(U)]/2.
$$

The first term uses the posterior mean and the existing physical cost.
The first move receives full credit for its information and later conditional
increments receive half credit because the tail will be replanned. This is
a heuristic choice. Weight zero gives nominal planning with the same online
learning. The reward is in cost units per nat. Joint information is exact
for the assumed fixed-design linear Gaussian experiment. The control rule
approximates the value of learning. It does not integrate over future
observations and contingent actions as a Bayes-optimal controller would.

## API and timing

Install the [pinned CPU integration](../README.md#development-checks-and-phase-1-probes).
Use `GaussianBelief` from `robotorchan_mpc.estimation` for the gain vector.
The following functions live in `robotorchan_mpc.information`.

- `InformationMPC(belief, sequences, noise_variance, weight, deadline_seconds=None)`
  copies a finite CPU NumPy float64 array of shape (candidate count, horizon,
  input dimension). Supply positive noise variance and nonnegative weight.
  `information()` returns the blended information for each candidate before
  weighting. Generate small candidate sets explicitly. Full enumeration grows
  exponentially with horizon for a fixed alphabet.
- `solve(problem)` requires scalar `LinearDynamics` with B equal to the current
  belief mean row. Construct a new snapshot and model version after updating.
  Known forcing is allowed. Phase 7 additive tubes are excluded. Each sequence
  goes through `PlanResult` checks including soft costs, terminal limits and
  changes from the previous applied input. Ties favor the first row.
  OPTIMAL and INFEASIBLE refer only to the supplied set. A timeout or numerical
  failure discards partial search results. The deadline is checked in seconds
  and does not interrupt an ongoing computation.
- `plan.objective` is physical cost without the information reward.
  `plan.iterations` counts attempted sequences. Only advance a simulation
  when `plan.action` is available.
- `update_gain(prior, applied, residual, noise_variance)` returns a fresh
  posterior using the [Phase 8 filter](phase8.md) on a static gain vector
  observed with row H equal to the applied input. Pass the realized scalar
  residual above exactly once. The input effect is still present in this
  residual. Never update from planned future inputs or simulated predictions.

[Tests](../tests/test_information.py) use an independent NumPy log determinant,
batch Gaussian regression with correlated gains and repeated observations,
and direct scalar enumeration. They check both moments and information within
1e−12 absolute error, causal timing, constraint filtering and failure cases.

## Matched study

Run the [notebook](../examples/phase13.ipynb). The example function
`robotorchan_mpc.information_example.simulate(gain, errors, weight=...)`
returns realized states, applied inputs, pre-update predictions, gain moments,
cumulative cost and any failure. Hidden gains and errors enter only the plant.
Both arms start at zero with previous input zero, $A=0.7$, one-second steps,
gain prior $N(0.55,0.25^2)$ and process variance $0.04^2$.
The reference is zero until state index 5, then 0.6. Both plan two steps,
enumerating all nine pairs from {−0.5, 0, 0.5} under limits $|x|\le1.5$,
$|u|\le0.5$ and $|\Delta u|\le1$. Weights Q=P=1 and R=0.1 are fixed.
Realized cost sums next-state squared tracking error and 0.1 times squared
input once per applied move.

Seed 131 generates 32 independent test pairs with gains uniform on [0.35, 0.95]
and ten shared Gaussian errors per pair. This gain distribution differs from
the design prior. All 64 episodes completed within the two-second per-solve
deadline and without physical violations above 1e−6.

| Mean per episode | Nominal | Information weight 0.16 | Paired change (95% interval) |
|---|---:|---:|---:|
| Cumulative cost | 0.286973 | 0.444816 | +0.157843 [0.125517, 0.190169] |
| One-step RMSE | 0.052632 | 0.051014 | −0.001617 [−0.004626, 0.001392] |
| Absolute gain error at 3 s | 0.193182 | 0.038277 | −0.154904 [−0.192737, −0.117072] |
| Final absolute gain error | 0.029773 | 0.021576 | −0.008197 [−0.016234, −0.000161] |
| Final gain standard deviation | 0.038040 | 0.031440 | −0.006600 [−0.007327, −0.005873] |
| Fixed probe RMSE | 0.014887 | 0.010788 | −0.004099 [−0.008117, −0.000080] |

Intervals are approximate paired Student intervals for mean differences.
The final noiseless prediction probes use inputs ±0.5, so their RMSE equals
half the absolute gain error. The on-policy one-step comparison includes
process noise and different applied actions. Its interval includes zero.
Early identification came at a higher tracking and effort cost.
Nominal state checks do not bound the true state under gain error or noise.
No robustness, stability, recursive feasibility or deployment guarantee follows.
