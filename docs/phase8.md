# Phase 8 · Estimation with delayed sensor channels

## Model and information available at a decision

Consider the discrete system sampled every `model.dt` seconds,

$$
x_{i+1}=A x_i+B u_i+E w_i+q_i,\qquad y_i=H x_i+r_i.
$$

The initial state is Gaussian with moments $(m_0,P_0)$ before the first measurement.
The known disturbance $w_i$ is optional. The independent, zero-mean Gaussian
process and measurement errors have discrete covariances $Q$ and $R$ respectively.
Errors are independent across steps and of the initial state. Sensor channels at
one step can be correlated. Assume acquisition and delivery patterns carry no
additional information about the state.

Decision $k$ follows exactly $k$ applied inputs. A finite reading $y_{ij}$ is
usable when acquired at $i\le k$ and delivered at $a_{ij}\le k$. For each row,
select the available rows of $H$ and the matching principal submatrix of $R$.
For predicted moments $(m,P)$ and those restricted matrices, Gaussian
conditioning gives

$$
K=PH^T(HPH^T+R)^{-1},\qquad
m^+=m+K(y-Hm),\qquad P^+=P-KHP.
$$

With no readings the moments are unchanged by measurement. The next prediction
has mean $A m^+ + B u_i + E w_i$ and covariance $A P^+ A^T+Q$.
The public `robotorchan.physics.extended_kalman_filter` computes the updates
with linear solves and the Joseph covariance form. The maps are affine here,
so linearization is exact under the stated model.

## API and timing

Install the [pinned integration](../README.md#development-checks-and-phase-1-probes).
The two public names live in `robotorchan_mpc.estimation`. All physical arrays
are CPU NumPy float64, with no implicit unit conversions.

- `GaussianBelief(mean, covariance)` snapshots a finite state vector of length
  nx and its symmetric positive semidefinite (nx, nx) covariance as read-only arrays.
- `estimate_state(model, prior, applied, observations, *, H, process_covariance, measurement_covariance, arrivals=None, W=None) -> GaussianBelief`
  accepts a `LinearDynamics` model and the original step-zero prior.
  Supply `applied` with shape (k, nu), including a (0, nu) array at startup.
  For a model with E supply known history `W` of shape (k, nw). Keep future
  disturbance forecasts separate.
- `H` has shape (ny, nx). Process covariance is symmetric positive semidefinite
  (nx, nx) and measurement covariance is symmetric positive definite (ny, ny).
  These are independent of MPC cost weights.
- `observations` has shape (T, ny), T ≥ k+1. A NaN denotes a missing component.
  Available infinities are invalid. Optional `arrivals` is an int64 array of the
  same shape with zero-based delivery steps at or after acquisition, including
  placeholder steps for missing values. Omission means immediate delivery.

The adapter masks undelivered values and replays rows 0 through k in acquisition
order using actual inputs. A late channel joins its original row exactly once,
preserving within-row noise correlations. Only the final filtered moments are
returned. Earlier estimates and plans stay frozen. Reusing the latest posterior
as the replay prior would double count evidence. At fixed dimensions, history
costs linear time and memory per call and quadratic total time across a run.

## Controller example and verification

The [notebook](../examples/phase8.ipynb) constructs a fresh `HorizonProblem` with
`x0=belief.mean`, the last applied input for rate limits, and `t0=k * dt`.
It checks `plan.action` before advancing the simulated plant. With seed 81,
the position standard deviation grows from 0.19612 m to 0.54402 m by step 2
during the gap. At step 4, sample 1 arrives alongside sample 4 and the standard
deviation is 0.16148 m. All eight nominal plans passed validation.

[Tests](../tests/test_estimation.py) construct the joint trajectory covariance by
mapping independent initial and process errors through powers of A. A single
block conditioning solve over delivered observations matches both current
moments at five cutoffs within absolute and relative tolerances of 1e−12.
Separate checks perturb withheld values and propagate through a sensor outage.

This is certainty-equivalent planning. The covariance does not tighten limits,
and the Phase 7 tube assumes a known initial state. Feasible estimates and plans
do not guarantee that the true state stays inside constraints.

## Moving horizon estimation decision

Defer MHE. The unconstrained linear Gaussian model already admits exact conditioning.
A constrained or robust estimator would need a window length, a cost summarizing
information before that window, a policy for older delayed samples and explicit
handling of infeasible solves. Full replay is intended for short simulations.
