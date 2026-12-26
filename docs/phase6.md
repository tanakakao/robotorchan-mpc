# Phase 6 · Calibrated physical dynamics with GP residuals

Install the [pinned GP dependencies](../README.md#development-checks-and-phase-1-probes). The [notebook](../examples/phase6.ipynb) uses only CPU float64. The optional GP integration remains separate from the base install.

## Composing transitions

Import `GPDynamics` from `robotorchan_mpc.gp_dynamics`. Its extended constructor is
`GPDynamics(model, nx, nu, dt, target, domain, nominal=None, output_map=None)`.

- With `target="residual"`, supply a frozen differentiable Torch function `nominal(x, u, dt)` returning the **full next state**, shape (nx,). It receives original coordinates and the fixed step in seconds. Do not add the initial state a second time.
- The optional fixed matrix M = output_map has shape (nx, r) for r GP outputs. Omit it for identity when r = nx. The columns convert GP output coordinates to state increments for residual and delta models. Keep the matrix and model fixed during optimization.
- Train on residuals in the corresponding output coordinates. For a full-state identity map the target is measured next state minus nominal next state. A reduced sensor can instead measure a transfer directly. Training and calibration occur offline.

For latent posterior mean μ at [x, u], the predicted transition is b(x, u, dt) + M μ. The baseline b is the nominal transition for residuals, x for deltas and zero for direct next-state targets. `step`, `rollout`, `linearized_rollout` and `as_nonlinear()` retain their [Phase 5 contracts](phase5.md). The controller uses the composed mean and its derivatives. No risk penalty is added.

Let A[k] differentiate the entire composed transition with respect to state, and E[k] select the r GP errors at stage k. The first-order propagation is

    L[0] = 0
    L[k+1] = A[k] L[k] + M E[k]
    covariance = L K Lᵀ

K is the time-major joint latent covariance along the nominal trajectory. Applying M to each innovation retains cross-time and cross-state dependence. This calculation conditions on the calibrated parameter, exact initial state and fixed inputs. It excludes parameter, process and new measurement noise.

## Two-tank calibration

`robotorchan_mpc.tank_example.fit_tanks(seed=17)` returns TankModels with the fitted exchange rate, physical LinearDynamics, GP-only and hybrid GPDynamics, and upstream GaussianCalibration object. The benchmark uses an explicit discrete balance with Δt = 0.5 s. V₁ and V₂ are in litres, d = V₁ − V₂ and pump command u is in L/s. A positive signed transfer moves liquid from tank 1 to tank 2.

    q_nom = Δt (u + k d)
    q_true = Δt (u + 0.18 d + 0.04 d³)
    V_next = V + [−1, +1]ᵀ q

The linear coefficient has units s⁻¹ and the cubic coefficient L⁻² s⁻¹. The synthetic plant supplies training measurements and evaluation truth. The predictors do not consume its cubic coefficient. The training grid has five initial V₁ values from 0.4 to 1.6 L at fixed total 2 L, crossed with five pump settings from −0.3 to 0.3 L/s. A single metered transfer has independent Gaussian noise variance 4 × 10⁻⁶ L². There are no duplicate measurements from the opposite tank.

The prior on k is Gaussian with mean 0.15 s⁻¹ and standard deviation 0.05 s⁻¹. The discrepancy is a zero-mean GP with fixed RBF length scale 0.6 after scaling each volume from [0, 2] and pump from [−0.3, 0.3] to [0, 1]. Kernel variance is 0.04 L². Upstream GaussianCalibration marginalizes the discrepancy, then fit_calibration_map estimates k. The example rejects a nonstationary fit or a rate outside 0 < Δt k < 1. These checks do not establish identifiability.

For an independent reference let a = Δt d, y be measured transfers, C the kernel plus the observation noise diagonal, and m, σ the prior mean and standard deviation. Differentiating the quadratic negative log posterior gives

    k_MAP = (aᵀ C⁻¹ (y − Δt u) + m/σ²) / (aᵀ C⁻¹ a + 1/σ²).

The [tests](../tests/test_hybrid.py) reconstruct the kernel in NumPy and check this estimate and the conditional mean and variance. The hybrid GP conditions on y − q_nom at the fitted rate using the same kernel and observation variance. This is conditional prediction from the original data. No second independent likelihood is applied. The GP-only predictor conditions on y directly. The physical baseline uses the same calibrated rate with zero residual. All three share the transfer direction and data. No GP hyperparameters are tuned on the evaluation scenarios.

## Conservation and comparison

The vector [1, 1] annihilates the transfer direction. Every update therefore preserves total volume, and each linearized time block of the covariance has zero projection onto the total. Individual volumes can have nonzero variance with negative cross-covariance. The example makes no claim that conservation alone prevents negative volumes or overflow. Domain checks and hard state limits are separate.

The notebook compares tank 1 errors over four future samples for each of 32 held-out initial conditions and pump sequences. All models start from the same exact states. The other tank has equal and opposite errors. Paired resampling of whole scenarios gives percentile intervals conditional on this training set. A separate test applies four receding-horizon steps per model using the same nonlinear solver, exact feedback, weights, constraints and horizon. These checks concern a synthetic plant and do not imply general superiority, safety or recursive feasibility.
