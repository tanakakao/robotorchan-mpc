# Phase 4 · Nonlinear single shooting

Use the [base installation](../README.md) and [thermal example](../examples/phase4.ipynb). The solver needs NumPy and SciPy. It accepts the [horizon and cost contracts](phase2.md) and [optional soft state band](phase3.md). OSQP remains specific to linear MPC.

See [Phase 10](phase10.md) for linear prices and terminal bounds. The derivation here uses the default tracking objective.

## Discrete model

Import `NonlinearDynamics(nx, nu, dt, transition, jacobian, nw=0)` from robotorchan_mpc. The callbacks take positional arguments (x, u, w, t, dt). The transition returns the **next state**, shape (nx,). The Jacobian returns a pair of arrays A = ∂f/∂x and B = ∂f/∂u of shapes (nx, nx) and (nx, nu). These are derivatives of the discrete transition including any integration step. There is no automatic continuous-time integration. Use finite NumPy float64 arrays.

The callbacks must be deterministic, use a fixed model snapshot and accept read-only inputs. Time and step duration are in seconds. When nw is zero, w is None. Otherwise supply the entire known forcing sequence W of shape (N, nw). The solver holds forcing fixed when differentiating. Methods step and rollout follow Phase 2. The method `linearize(x, u, *, w=None, t=0.0)` evaluates and validates the two Jacobians. The caller is responsible for their mathematical accuracy and for model validity throughout trial trajectories.

## Solver and derivative

Import `NonlinearMPC(atol=1e-6, max_iter=200, deadline_seconds=None)` from robotorchan_mpc.nonlinear_mpc. Call `solve(problem, *, initial_inputs=None)`. The optional initial guess has shape (N, nu) and defaults to the input reference. Only this starting guess is clipped to the input box. The solver also accepts LinearDynamics with constant A and B.

Stack inputs by stage in z. Let E[k] select control k from z. Eliminating state variables by forward prediction gives the sensitivity recurrence

    D[0] = 0
    D[k+1] = A[k] D[k] + B[k] E[k].

Here D[k] is the derivative of state k with respect to all controls. If L[k] is the state part of the cost, its input gradient contribution is D[k]ᵀ ∇L[k]. Use Q through stage N−1 and P at N. For a change d[k] = u[k] − u[k−1], add 2 S d[k] to gradient block k and subtract it from block k−1 if k > 0. The previous applied input is fixed. Add the input tracking contribution 2 R (u[k] − u_ref[k]).

For positive soft-band weights, the minimum admissible slack is the absolute componentwise distance to the band. Let r = x − clip(x, lower, upper). Its weighted square contributes 2 weights ⊙ r to the state gradient, including zero on the boundary. The solver reconstructs the minimum slack and passes it to PlanResult. Hard bounds are unchanged.

SciPy SLSQP minimizes the resulting scalar using analytic derivatives and ftol 1e−10. Input bounds are native. The lower and upper state margins must be nonnegative, with Jacobian rows D[k] and −D[k]. Input changes use the corresponding signed difference rows. The fixed initial state is checked separately. Dense sensitivities are intended for short horizons.

## Result interpretation

OPTIMAL means SLSQP reported local success. A nonconvex solve can stop at a poor stationary point. For example, in the one-step test x₁ = u² the objective (u² − 1)² + u²/2 has zero derivative at u = 0. Starting at 0.6 yields the minimizer √0.75 on [0, 1]. Select an appropriate guess and compare independent references when possible.

After success the controller rolls out again and PlanResult independently checks dynamics, bounds, changes, slacks and objective. Only a feasible successful candidate exposes an action. An initial state outside the hard box beyond atol gives INFEASIBLE. An unsuccessful local search gives UNKNOWN because it cannot establish global infeasibility. Invalid numerical evaluations give NUMERICAL_FAILURE. A bad user guess shape raises ValueError. The deadline is checked during optimization and after validation, with TIMEOUT withholding any action. Successful solve_seconds includes initialization, optimization and final rollout up to validation. No hard real-time or safety guarantee follows.

## Verification

The [tests](../tests/test_nonlinear_mpc.py) use a normalized thermal benchmark with four 0.25 s intervals, t₀ = 2 s and cubic cooling.

    x[k+1] = x[k] + 0.25 (u[k] − 0.3 x[k]³ + w[k] + 0.01 t[k])

A separate direct transcription optimizes four future states and four inputs, enforcing the four dynamics equalities explicitly. It uses independent objective code and numerical derivatives. The comparison uses absolute tolerances 2e−5 for unit-scale trajectories and 1e−8 for the objective to accommodate different stopping criteria and finite-difference error. Centered differences with step 1e−6 check the cost gradient and every margin derivative to 1e−8 absolute tolerance at smooth unit-scale points. A coupled two-input example checks cross-stage indexing.

The notebook uses the unforced variant without the time trend, a reachable target and exact simulated state feedback. It shifts the input guess after each step. It is a deterministic demonstration with no measurement or process noise.
