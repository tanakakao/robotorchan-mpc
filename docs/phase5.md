# Phase 5 · GP dynamics

Install the [pinned CPU integration](../README.md#development-checks-and-phase-1-probes). The [notebook](../examples/phase5.ipynb) fits an increment model, differentiates predictions and compares nominal MPC with the same controller using known dynamics. The base package does not import Torch.

For a GP-only test run without OSQP, install pytest and run `python -m pytest -q tests/test_gp.py tests/test_gp_dynamics.py tests/test_hybrid.py`. Selecting by marker across the entire suite also imports the QP tests during collection.

## Model contract

Import `GPDynamics(model, nx, nu, dt, target, domain)` from `robotorchan_mpc.gp_dynamics`. Pass a freshly fitted model in evaluation mode and leave its parameters, transforms and training data fixed. Create a new adapter and model version after any update. Use CPU float64 throughout. The pinned robotorchan SingleTaskGP and SingleTaskVariationalGP are tested via the public BoTorch posterior. The supported contract requires an unbatched Gaussian GPyTorchPosterior. Exact multi-output and scalar variational models have runtime coverage.

Each query concatenates the state and input in that order. The domain is a finite Box of length nx + nu in original units, including its endpoints. Supply bounds for which the model is intended to be used. Inclusion alone does not establish training support. The autonomous model represents one fixed period dt in seconds. No time or forcing channels are inferred. By default outputs follow state order. [Phase 6](phase6.md) adds a fixed output map and a residual target. Derivative targets and arbitrary feature maps are outside this interface.

- For target `next`, the posterior mean is the predicted next state.
- For target `delta`, add the current state to the predicted increment. Differentiation includes the identity term. The initial state is treated as exactly known.
- The model owns input normalization and output inversion. Use affine outcome transforms that preserve the Gaussian posterior. Queries always use observation_noise=False. The covariance describes latent function uncertainty in original output units squared. It excludes measurement noise, process disturbances and initial uncertainty.

Use `step(x, u)` for vectors (nx,) and (nu,). Use `rollout(x0, U)` for an input array (N, nu) to get a differentiable nominal path (N+1, nx). The adapter rejects invalid shapes, dtype, nonfinite values and out-of-domain queries. Before the first differentiable variational prediction it primes the public posterior under no_grad, preventing the inducing-factor cache from retaining that query's autograd graph. This initialization does not train the model. Avoid previously cached differentiable predictions on the same variational model before wrapping it.

## Correlated first-order prediction

`linearized_rollout(x0, U)` returns LinearizedPrediction with fields mean (N+1, nx), marginal (N+1, nx, nx) and joint ((N+1) nx, (N+1) nx). The mean is the composed nominal trajectory. Nonlinear expectation corrections are excluded.

Query the latent GP once at the N nominal state-input pairs to obtain K, the joint covariance of the stacked function errors ε. Paired time and output indexing in GPyTorch puts both interleaved and task-major distributions into time-major order. No output covariance is added by hand. The fitted multi-output example models independent channels. A correlated posterior can also couple channels, and state propagation can couple them even when K does not.

Let A[k] be the state Jacobian of the predicted next state at the nominal point. Let E[k] extract ε[k] from the stacked errors. Keeping terms linear in the state perturbation and function error gives

    δx[0] = 0
    δx[k+1] ≈ A[k] δx[k] + ε[k]
    L[0] = 0
    L[k+1] = A[k] L[k] + E[k]
    Cov(vec X) ≈ L K Lᵀ

Stack L by time, including the zero block for the initial state. The marginal covariances are diagonal blocks of the joint result. For a shared constant random increment with covariance C this gives block (i,j) equal to i j C. The [tests](../tests/test_gp_dynamics.py) verify both covariance layouts, including the singular case. Independent temporal resampling would give only 3 C at step three instead of 9 C.

Matrices are checked for finiteness, symmetry and positive semidefiniteness. The absolute roundoff allowance is 100 times matrix dimension times float64 epsilon times the greater of one and the largest absolute entry, for unit-scale problems. The adapter averages the two triangles within tolerance and neither clips eigenvalues nor adds jitter. Dense covariance and eigenvalue checks are intended for short horizons. The approximation omits uncertain input locations beyond the first-order recurrence. It does not generate coherent nonlinear sample paths or guarantee chance constraints.

## Using the controller

Pass `gp.as_nonlinear()` as the model of a [Phase 4 problem](phase4.md). This boundary converts NumPy arrays to Torch and returns detached NumPy mean and Jacobian values to SciPy. The Torch rollout remains differentiable. The optimizer uses only the mean. Domain violations during trial predictions stop the solve without a proposed action. Choose the prediction domain to cover trial inputs and states, then inspect the result before simulation.

The notebook compares two deterministic controllers with the same weights, horizon, bounds, plant and step budget. It has no random evaluation noise. The example illustrates integration on one held-out trajectory and supplies no statistical performance or stability guarantee.
