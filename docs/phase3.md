# Phase 3 · Constrained linear MPC

Install the [qp extra](../README.md) and run the [closed-loop notebook](../examples/phase3.ipynb). The controller accepts the fixed-period float64 [Phase 2 problem](phase2.md). Importing the base package does not import OSQP.

See [Phase 10](phase10.md) for linear prices and terminal bounds. The derivation here uses the default tracking objective.

## Sparse formulation

The decision vector z stacks X, U and optionally s, flattening each block in time-major order. With N stages, the equality rows fix X[0] to the estimate and impose

    X[k+1] − A X[k] − B U[k] = E W[k].

The right side is zero without disturbance channels. All states including both endpoints and all inputs have hard box bounds. Let D be the block first-difference matrix with identity on the diagonal and negative identity immediately below it. With b = (previous, 0, …), the input changes are DU − b. Add b to the lower and upper change limits when bounding DU. The first change always uses the previous applied input.

For each squared error (Mz − r)ᵀ L (Mz − r), add 2 Mᵀ L M to the OSQP Hessian and −2 Mᵀ L r to its linear vector. Use the X selector with block weights (Q,…,Q,P), the U selector with repeated R, and optionally the differenced U selector with repeated S and target b. The solver omits constant terms. PlanResult recomputes the full physical objective independently. Positive definite R gives a unique input optimum for a feasible convex problem under the stated weight assumptions.

## Optional inner band

Pass both `soft_state_bounds=Box(lower, upper)` and `slack_weights=weights` to HorizonProblem. The inner box must be contained in the hard state box. Each weight is positive, shape (nx,) for the vector. Omit both to solve without slack variables.

For each state component and sample including the initial and terminal rows, impose s ≥ 0, X + s ≥ lower and X − s ≤ upper. Add the sum of weights times squared slacks to the objective. Each slack has the corresponding state unit, its weight has cost units per squared state unit. An initial excursion incurs a fixed minimum cost because X[0] is fixed. Hard constraints remain in force.

A candidate for this problem must include `slack` with X's shape. The result reports `soft_residual` (signed inner box residual before slack), `slack`, and `slack_cost`. Positive residuals are physical excursions. Feasibility checks slack nonnegativity and coverage as well as every hard constraint. The ordinary `state_residual` still measures the outer box.

## Solve and advance

`robotorchan_mpc.linear_mpc.LinearMPC(atol=1e-6, max_iter=10000, deadline_seconds=None)` creates a controller. Call `solve(problem, warm_start=None)` with the optional previous PlanResult as a keyword. Each call builds a fresh OSQP instance. A warm start requires an accepted previous plan with matching model version and input shape. The guess drops its first input, repeats the last and predicts states from the current estimate and forcing. It initializes slacks to the positive inner residual. The guess need not satisfy constraints. No factorization reuse or speedup is assumed.

The independent absolute tolerance defaults to 1e−6 for the unit-scale examples, leaving room over OSQP's 1e−8 absolute and relative tolerances. Rescale heterogeneous channels and select a justified tolerance. OSQP's solved status is necessary for a proposal. The controller rejects inaccurate or unrecognized termination and iteration limits as UNKNOWN, primal infeasibility as INFEASIBLE, and numerical failures without a command. Even OPTIMAL with failed independent checks gives no action.

The optional positive wall-time budget starts before assembly. OSQP gets the remaining time at setup. A second elapsed-time check after plan validation discards overruns as TIMEOUT. The reported solve_seconds covers warm initialization, assembly, setup and solve up to candidate extraction, or elapsed time at rejection for a wall-time overrun. This is a rejection policy with no hard scheduling guarantee.

Use the first proposed input only after checking `plan.action is not None`. Otherwise stop the simulation or use a separately validated application policy. The caller advances the plant and updates the estimate, references, forcing, time and actual previous input. There is no implicit actuation.

## Evidence

[Tests](../tests/test_linear_mpc.py) compare the complete control sequence with backward finite-horizon Riccati recursion at matching P and inactive bounds. A separate condensed SciPy SLSQP solve eliminates all states and checks tracking with known disturbances, change costs and active limits. Additional cases cover coupled inputs, both sides of the soft band, infeasibility, timeout, iteration exhaustion and warm versus cold solutions. The notebook's deterministic integrator starts at 1. With zero input it remains there. The twelve-step experiment with horizon six illustrates one trajectory and gives no general stability or recursive feasibility guarantee.
