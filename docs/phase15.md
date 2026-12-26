# Paired tracking benchmark

## Run and inspect

From a checkout with Python 3.11–3.13, install `python -m pip install ".[qp]"`. Set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` before starting Python. Run `python -m robotorchan_mpc.benchmark > report.json`. Compare the result with the [archived CPU report](../benchmarks/phase15.json) and [audit](../docs-internal/phase15-audit.md). The [notebook](../examples/phase15.ipynb) demonstrates a small subset. Its seeds overlap the evaluation panel.

## Experiment and theory

In normalized coordinates, position and velocity obey p′ = v and v′ = a p + b v + u. The double integrator, damped spring and local upright pendulum use (a,b) = (0,0), (−2,−0.4) and (1,−0.1) respectively. Exact zero-order hold gives A,B at 0.2 s. The upright approximation is local. These are synthetic systems.

Each arm sees the exact current state. Start with zero input and track zero. The first two draws from NumPy default_rng(seed) are uniform on [−0.45,0.45). Next draw ten independent two-component Gaussian errors with standard deviation 0.01, added after each step and hidden during planning. Replay each path across arms. The default evaluation uses seeds 15100–15115, with no fitting or tuning. Development checks use 15000–15001.

Use Q = diag(4,1), R = 0.2. Minimizing the stage cost plus quadratic value at Ax + Bu gives K = (R + BᵀPB)⁻¹BᵀPA. Substitution gives the discrete Riccati equation P = Q + AᵀP(A − BK). SciPy solves for the stabilizing P once per plant. Both six-step MPC formulations use this terminal weight. [OSQP](phase3.md) optimizes states and controls. [SciPy SLSQP](phase4.md) eliminates states by simulation. Each starts cold with its controller defaults. The LQR baseline clips −Kx to the move interval around the previous input and then to the input box. It has no state lookahead.

Absolute limits are (1,2) for state, 2 for input and 0.6 for change. Each MPC plan passes the library validation before use. Check every applied input and change and each resulting state with tolerance 1e−6. Stop at the first rejected decision, nonfinite result, deadline miss or violation. No fallback. Violation duration beyond that point is unobserved.

## API and interpretation

`robotorchan_mpc.benchmark.benchmark(*, episodes: int = 16, deadline_seconds: float = 2.0) -> dict[str, object]` requires at least two paths and a finite positive deadline. Invalid arguments raise ValueError. More episodes extend the same seed range. The CLI writes the default dictionary as JSON.

- Under `results[plant][method]`, `attempts` includes failed decisions. Divide each failure count by episodes for the observed path frequency. `max_excess` pools absolute normalized excess across constraints.
- `seconds_p50_p95_p99` pools wall time for all attempted decisions including plan validation. Excludes problem snapshots, gain design and plant updates. Methods run in fixed OSQP, SLSQP, LQR order. Deadline detection can occur on return. These timings depend on host load.
- `mean_ci95` contains [mean, lower, upper] across complete episodes. Bounds use Student t with n−1 degrees of freedom and sample standard deviation divided by √n. These approximate marginal intervals can extend outside physical ranges. `cost_minus_osqp_ci95` uses within-seed differences. Suppress scores if any required path failed.
- Cost sums xᵀQx + uᵀRu at ten decisions and adds xᵀPx once at the end. Effort and moves sum squared inputs and changes. RMSE uses ten post-step positions. IAE, ISE and ITAE integrate absolute, squared and time-weighted absolute position error by right rectangles. Overshoot measures peak excursion across zero opposite the starting side. `last_outside_seconds` gives the final sample time outside ±0.05, zero if none. A value of 2 means settling is censored.

[Tests](../tests/test_benchmark.py) cover a one-step analytic optimum, unseen disturbance, violation, deadline and the paired comparison. No stability or deployment guarantee follows from this short simulation.
