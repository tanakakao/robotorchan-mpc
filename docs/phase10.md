# Phase 10 · Economic model predictive control

## Objective in physical units

For horizon $N$, add signed prices on **absolute** states and inputs to the
existing quadratic tracking and change penalties,

$$
J = J_{tracking} + \sum_{k=0}^{N} a_k^T x_k +
                          \sum_{k=0}^{N-1} b_k^T u_k.
$$

Positive coefficients charge for consumption and negative coefficients credit
production or terminal stock. The initial row is constant for a given solve.
The last state price applies once, alongside the terminal quadratic weight P.
To minimize money, express every term in the same currency, including slack
penalties. Convert rates to interval quantities before constructing the prices.
No automatic time scaling is applied.

For the sparse QP, the linear terms add $[a,b,0]$ in time-major order to
OSQP's linear vector, without altering the Hessian. For single shooting,
stacking $D=\partial X/\partial U$ gives the additional gradient
$b+D^T a$. This also accounts for future inventory value. The usual PSD
conditions on Q, P and S and positive definite R still hold. A strictly
linear program with zero R is outside this contract.

## API

- `QuadraticCost(Q, R, P, S=None, state_prices=None, input_prices=None)`
  takes optional finite NumPy float64 arrays of shape (N+1, nx) and (N, nu).
  Schedules are copied into read-only storage. The horizon is checked by
  `HorizonProblem` and by direct `evaluate` calls. Supply new schedules for each
  decision. Omitted prices contribute zero.
- `HorizonProblem(..., terminal_bounds=Box(lower, upper))` optionally narrows
  the hard state box at the final row. Equal endpoints fix inventory. Soft
  penalties cannot relax this limit. Tube margins apply to the narrower box,
  so a positive terminal margin can make an exact target infeasible.
  `state_limits()` returns fresh physical bounds before tightening.
- `LinearMPC` and `NonlinearMPC` use these terms. SLSQP receives pinned terminal
  coordinates as equalities with a tighter stopping tolerance of 1e−13.
  More equalities than decision variables return UNKNOWN. Nonlinear solutions
  remain local. Check `plan.action` before advancing any simulated plant.
  `PlanResult.objective` includes reference constants and all priced rows.
  `state_residual[-1]` uses the terminal box. Scenario replay checks it too.

The [tests](../tests/test_economic.py) compare both backends to a two-period
analytic optimum (0.65, 0.35) within 1e−7 absolute error and check the condensed
gradient by centered differences of a separate scalar expression. They also
exercise mixed terminal constraints, invalid prices and infeasible delivery.

## Matched tank example

Install the qp extra and run the [notebook](../examples/phase10.ipynb).
`robotorchan_mpc.economic_example.pump_run(prices, demand, economic=...)`
takes two equal-length one-dimensional float64 schedules. Tariffs and withdrawals
are announced in full before the first decision. Each policy uses OSQP with
a two-second deadline per solve, replanning on the remaining intervals until
the same closing time. The plant observes exact flow and inventory.

| Quantity | Value |
|---|---|
| Interval | 1800 s, or 0.5 h |
| Inventory x | 0.5–3.5 m³, opening and closing 2 m³ |
| Pump flow u | 0–2 m³/h, previous flow 1 m³/h |
| Allowed flow change | ±1 m³/h per sample |
| Withdrawal d | m³/h, known to both controllers |
| Power intensity | 1.5 kWh/m³ |
| Tariff p | USD/kWh |
| Wear coefficient | 0.01 USD per hour per (m³/h)² |

The balance is $x_{k+1}=x_k+0.5(u_k-d_k)$. Tracking minimizes squared deviation
from 2 m³ plus 0.1 times squared flow per stage, normalized by 1 m³ and 1 m³/h
respectively, with unit final tracking weight. Economic control sets Q and P
to zero, $R=0.005$, and $b_k=0.75 p_k$. The common closing constraint fixes
total pumped volume, so cost differences come from timing and wear.

Compare actual flows under one accounting rule. The bill in USD is
$\sum_k (0.75 p_k u_k + 0.005 u_k^2)$. Summing overlapping MPC objectives
would count future periods repeatedly. `PumpRun` reports inventory, flow,
electricity, wear, total USD and a failure status. Failed runs stop before the
rejected action. Their partial bills cannot be compared with complete runs.

For 24 matched profiles (seed 101), mean bills were USD 1.24271 tracking and
0.70976 economic. Mean inventory RMSE increased from 0.01493 to 0.58132 m³.
The fixed tariff and perfect schedule information limit generalization.
No uncertainty in forecasts, efficiency or actuator response was simulated.
