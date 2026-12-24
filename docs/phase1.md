# Phase 1 numerical probes

Follow the [install guide](../README.md) and run the [notebook](../examples/phase1.ipynb). Both problems use normalized, dimensionless quantities and one unit of time per step. They are separate experiments with different state dimensions.

## A constrained reference with a known optimum

`robotorchan_mpc.qp_probe.solve_qp(ceiling: float = 1.0)` returns float64 state and input arrays of shapes (3, 1) and (2, 1), followed by the scalar objective. The fixed initial state is 1. The two future states satisfy

    x[k+1] = x[k] + u[k],   0 <= x[k+1] <= ceiling,   |u[k]| <= 1/2.
    J = (x[1]^2 + x[2]^2 + u[0]^2 + u[1]^2) / 2.

The objective weights both future states, including the terminal state. There is no previous-input term or rate bound in this problem. The decision vector is (x1, x2, u0, u1). An identity Hessian implements OSQP's half-quadratic convention. Equality rows fix x1 − u0 = 1 and x2 − x1 − u1 = 0. Identity rows impose the boxes.

At the default ceiling, x1 lies in [1/2, 1]. For fixed x1 the last input is −x1/2 by stationarity and is feasible over this range. The reduced cost is (1.5 x1² + (x1 − 1)²)/2. Its free minimum at 0.4 violates the lower bound. Strict convexity gives the unique solution x1 = 1/2, x2 = 1/4, u0 = −1/2, u1 = −1/4, J = 5/16. A ceiling below 1/2 makes even the first step impossible.

The probe accepts only OSQP's exact status string `solved`. It checks shape, finiteness, both future states, inputs, reconstructed differences and cost outside the solver. The 1e−7 absolute tolerance on unit-scale values leaves headroom over 1e−9 absolute and relative stopping settings. These checks establish numerical consistency. The analytic solution and a separate input-only SciPy SLSQP solve test optimality. Negative or nonfinite ceilings raise ValueError. Unsuccessful termination or invalid results raise RuntimeError. There is no action selection.

## One-step GP and input derivatives

`robotorchan_mpc.gp_probe.fit_transition() -> SingleTaskGP` fits a CPU float64 model and returns it in evaluation mode. The example seeds Torch with 17. Training uses the 64 points of a Cartesian grid with coordinates 0, 1/3, 2/3 and 1. Features are position p, velocity v and input u. Independent outputs are the **next state** in the same state order.

    p_next = p + 0.2 v
    v_next = 0.8 v + 0.1 u²

The noiseless synthetic targets have an assumed fixed observation variance of 1e−5 per channel for fitting. No process noise is added. Upstream standardization and posterior inversion give means and variances in the original output units and their squares. For a query of shape (1, 3), use `model.posterior(query, observation_noise=False)` for latent mean and variance, each (1, 2). Including observation noise adds 1e−5 to each marginal variance. These are single-point marginals. No joint trajectory distribution has been constructed.

At (0.35, 0.45, 0.55) the target is (0.44, 0.39025) and the input derivative of next velocity is 0.2u = 0.11. The tests allow 0.005 absolute interpolation error (under 1% of the output range) and 0.02 slope error for the coarse grid. Separately, Torch gradcheck compares all mean and variance derivatives of the **same fitted model** with centered differences. A 1e−5 step is small relative to the grid spacing while resolving changes in float64. Absolute tolerance 1e−8 covers near-zero derivatives and relative tolerance 1e−4 covers larger slopes. This checks differentiation, independently of interpolation accuracy. No model refit occurs during differentiation.
