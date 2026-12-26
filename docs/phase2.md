# Phase 2 · Linear prediction and plan validation

Start with the [base install](../README.md) and [executable example](../examples/phase2.ipynb). The example uses a known optimum, so it needs no solver. All names below are importable from `robotorchan_mpc`. The Phase 1 probes remain separate.

## Linear model and sampling

A model has a fixed period Δt in seconds. For state dimension nx, input dimension nu and optional disturbance dimension nw, the discrete model is

    x[k+1] = A x[k] + B u[k] + E w[k]
    t[k]   = t0 + k Δt

Use `LinearDynamics(A, B, dt, E=None)` for **discrete** matrices. Use `LinearDynamics.from_continuous(A, B, dt, E=None)` for coefficients of the derivative. A is square (nx, nx), B is (nx, nu) and E is (nx, nw). Dimensions and the finite period must be positive. The model exposes nx and nu.

For continuous coefficients F, G, H and piecewise constant u and w, augment the state with those held values. Their derivatives are zero. Exponentiating the augmented generator gives

    exp(Δt [[F, G, H],     = [[A, B, E],
            [0, 0, 0],        [0, I, 0],
            [0, 0, 0]])       [0, 0, I]].

Thus A = exp(F Δt) and [B E] is the integral of exp(F s)[G H] from 0 to Δt. SciPy's matrix exponential avoids an inverse of F. For a double integrator with acceleration as the input, this gives A = [[1, Δt], [0, 1]] and B = [[Δt²/2], [Δt]]. No stochastic diffusion is discretized.

- `model.step(x, u, *, w=None, t=0.0)` predicts one state. Absolute time is checked for finiteness. A time-invariant map uses the fixed period stored on the model.
- `model.rollout(x0, U, *, W=None, t0=0.0)` gives a new array X. For N ≥ 1, x0 is (nx,), U is (N, nu), X is (N+1, nx). X[0] is x0. Row k of U and W drives the transition to X[k+1]. Each single step takes one-dimensional rows.
- Supplying E requires an explicit w or W of shape (nw,) or (N, nw). Without E omit disturbances. These are known forcing values or predictions. There is no measurement model or automatic sampling.

Use ordinary finite NumPy float64 arrays throughout, including for scalar channels. The reference path rejects mismatched shapes and dtypes. Models, weights, bounds, problems and results keep read-only copies. Prediction does not change the caller's arrays or plant.

## Cost and constraints

`QuadraticCost(Q, R, P, S=None, state_prices=None, input_prices=None).evaluate(X, U, *, x_ref, u_ref, previous)` computes a scalar to minimize. With both [price arrays](phase10.md) omitted, define e = X − x_ref, v = U − u_ref and d = `input_changes(U, previous)`. The reference arrays match X and U exactly. The previous input is the last **applied** vector of shape (nu,). Thus d[0] = U[0] − previous and d[k] = U[k] − U[k−1] thereafter. Changes are in input units per sample. Convert a physical slew limit per second to a per-sample limit using Δt.

    J = e[N]ᵀ P e[N] + Σ(k=0…N−1) (e[k]ᵀ Q e[k] + v[k]ᵀ R v[k] + d[k]ᵀ S d[k])

There is no half factor or automatic time scaling. Omit S to omit the last summand. The caller chooses weights consistent with physical units. Q and P have size nx, R and S size nu. Matrices must be symmetric. Q, P and S must be positive semidefinite, R positive definite. For an n-dimensional matrix, the numerical rank threshold is n times float64 machine epsilon times the largest absolute eigenvalue. This admits roundoff near zero for singular Gram matrices. Negative diagonal entries are rejected. R's smallest eigenvalue must exceed the threshold. The implementation does not modify eigenvalues.

`Box(lower, upper).residual(values)` uses finite per-channel vectors with lower ≤ upper. It returns the signed componentwise maximum of lower − values and values − upper for each row. A positive value violates a bound. State bounds apply to **all** rows, including the estimate and terminal state. Input bounds apply to U and optional change bounds to d. The base boxes are hard and constant across the horizon. A [terminal box](phase10.md) can further constrain the final state. A [feedback tube](phase7.md) tightens the nominal constraints for a linear model.

## Controller boundary

Construct `HorizonProblem` with keyword arguments. Supply model, a nonempty model_version string, cost, estimate x0, x_ref, u_ref, previous, state_bounds and input_bounds. Optional arguments are change_bounds, terminal_bounds, W, t0, soft_state_bounds, slack_weights and tube. Only t0 defaults to 0.0. The others default to None. The length of u_ref sets N. The `Controller` protocol defines `solve(problem) -> PlanResult`. [Phase 3](phase3.md) implements it and adds optional soft state bands.

`PlanResult(problem, status, *, atol, X=None, U=None, slack=None, iterations=None, solve_seconds=None)` accepts a backend's reported SolveStatus and candidate. Supply slack with a soft-band candidate as described in [Phase 3](phase3.md). Iterations and solve_seconds are optional backend diagnostics. The caller owns timeout classification. This class does not measure a deadline or prove optimality.

- With both arrays present, construction recomputes objective, state_residual, input_residual and optional change_residual. The first dynamics_residual row is X[0] − x0. Subsequent rows are X[k+1] − f(X[k], U[k], W[k]). Using the submitted states makes each local defect visible.
- Feasibility requires all equality magnitudes and signed inequality residuals to be ≤ the explicit nonnegative atol. Choose coordinates with comparable scales and a justified tolerance for every channel. The example uses 1e−12 for unit-scale values, comfortably above rounding error for two float64 steps. This scalar threshold is unsuitable when channels need different tolerances without rescaling.
- Only OPTIMAL together with feasible=True exposes `action`, a copy of U[0]. FEASIBLE_SUBOPTIMAL, INFEASIBLE, TIMEOUT, NUMERICAL_FAILURE, INVALID_INPUT and UNKNOWN always give None. Even a physically feasible candidate can accompany a failed termination.
- For failures without a candidate, omit both arrays. Feasibility, residuals and objective remain None. Successful statuses require a candidate. Invalid arrays or metadata raise ValueError. Numerical overflow can raise FloatingPointError. No fallback is selected.

## Stateful simulation

`LinearPlant(model, x0, *, t0=0.0)` stores true simulated state and time in seconds. `reset(x0, *, t0=0.0)` replaces both. The state property returns a copy for evaluation. Only `plant.step(applied, *, w=None)` advances time by dt and commits the next state. The caller supplies the actual input, which may differ from a proposal. Keep it for the next problem's previous field. A rejected step leaves the plant unchanged.

Simulation is deterministic and has no sensor, estimator or safety layer. Passing one plan check gives no recursive feasibility, stability or real-time guarantee.
