# Implementation status

Last updated 2026-12-26 UTC.

| Phase | Gate verdict |
|---|---|
| 1 Research and PoC | Merged in [PR #1](https://github.com/tanakakao/robotorchan-mpc/pull/1) |
| 2 Linear prediction and contracts | Merged in [PR #2](https://github.com/tanakakao/robotorchan-mpc/pull/2) |
| 3 Linear MPC | Merged in [PR #3](https://github.com/tanakakao/robotorchan-mpc/pull/3) |
| 4 Nonlinear MPC | Merged in [PR #4](https://github.com/tanakakao/robotorchan-mpc/pull/4) |
| 5 GP dynamics | Merged in [PR #5](https://github.com/tanakakao/robotorchan-mpc/pull/5) |
| 6 Physics and GP discrepancy | Merged in [PR #6](https://github.com/tanakakao/robotorchan-mpc/pull/6) |
| 7 Robust and stochastic linear MPC | Merged in [PR #7](https://github.com/tanakakao/robotorchan-mpc/pull/7) |
| 8 State estimation | Merged in [PR #8](https://github.com/tanakakao/robotorchan-mpc/pull/8) |
| 9 Adaptive MPC | Integrated into main via PR #10 after [PR #9](https://github.com/tanakakao/robotorchan-mpc/pull/9) |
| 10 Economic MPC | Merged in [PR #10](https://github.com/tanakakao/robotorchan-mpc/pull/10) |
| 11 Offline controller tuning | Merged in [PR #11](https://github.com/tanakakao/robotorchan-mpc/pull/11) |
| 12 Monitoring and fallback | Merged in [PR #12](https://github.com/tanakakao/robotorchan-mpc/pull/12) |
| 13 Information-aware control | Merged in [PR #13](https://github.com/tanakakao/robotorchan-mpc/pull/13) |
| 14 Stateful virtual plant | Merged in [PR #14](https://github.com/tanakakao/robotorchan-mpc/pull/14) |
| 15 Benchmark and release audit | Merged in [PR #15](https://github.com/tanakakao/robotorchan-mpc/pull/15). Owner approved BSD-3-Clause and v0.1.0 |

## Phase 1 evidence

Base `04541c0d09579ba51b06ea8274c6e22407520ea9`, branch `codex/phase1-poc`. The initial PR and Actions lists were empty. Commit `67f1799` adds the research package, tests and notebook. Commit `3d95806` adds CI. This evidence entry is a documentation follow-up in the same PR.

- [Audit and decisions](phase1-audit.md) records pinned upstream revisions, licenses, runtime probes, backend tradeoffs, dependency matrix and timing scope. NumPy/SciPy base, OSQP extra, separate Git-pinned CPU integration. Hatchling builds the package.
- From the checkout, `uv pip install -e ".[dev,qp]"`, `uv pip install --torch-backend cpu torch==2.15.0`, `uv pip install -r requirements-gp.txt` and `uv pip check` succeeded in the 3.12 environment. Also installed non-editable builds in 3.11 and 3.13 environments.
- `python -m pytest -q tests/test_qp.py` passed 14 tests. `python -m pytest -q -m gp` passed 2 with 14 deselected. Full `python -m pytest -q` passed 16 per Linux Python 3.11, 3.12 and 3.13. The 3.11 lower-bound run with `-m "not gp"` passed 14 with 2 deselected.
- `python -m robotorchan_mpc.qp_probe` gave J = 0.3125, U = (−0.5, −0.25), matching both analytic and SLSQP solutions. Infeasible and malformed results were rejected. `python -m robotorchan_mpc.gp_probe` gave latent mean (0.439855, 0.390708) and next-velocity input derivative 0.111693 (target 0.11). Finite differences passed for both mean and variance. [Notebook](../examples/phase1.ipynb) executed with nbclient and a 3.12 kernel. [Guide](../docs/phase1.md) covers equations, tolerances and signatures.
- `ruff check .`, `ruff format --check .` and `python -m build --installer uv` passed. Installed the wheel in an empty 3.12 environment, imported the base without Torch, robotorchan or OSQP, added the qp extra and reproduced the QP result.
- [Actions run 51615624377](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51615624377) passed all nine jobs at `3d95806`. Fast checks ran on Ubuntu and Windows 3.11–3.13, the separate GP jobs on both at 3.12, and distribution checks on Ubuntu 3.12. Check the PR for subsequent documentation revisions.

Phase 1 merged at `a6a7beb`. [Main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51616473393) passed.

## Phase 2 evidence

Base `a6a7beb2c10c47ee332dfa4f811cac217ee77610`, branch `codex/phase2-contracts`, implementation `4c8e67c`, [PR #2](https://github.com/tanakakao/robotorchan-mpc/pull/2). No other open PR was found at the start. This log is a follow-up in the same PR.

- [Theory, guide and API](../docs/phase2.md) and [notebook](../examples/phase2.ipynb) cover ZOH, pure prediction, tracking, hard boxes, a controller protocol, independent candidate checks and explicit plant steps. Base runtime dependencies unchanged.
- Linux CPU, float64. `python -m pytest -q tests/test_dynamics.py tests/test_costs.py tests/test_controllers.py` passed 48 tests. Analytic references include a singular double integrator with held disturbances and a driven exponential decay. Tests cover endpoint indexing, input changes against the actual previous input, invalid data, nonfinite costs, infeasible candidates and timeouts. No failed or suboptimal status produced an action.
- Additional local check on 3.12 with NumPy seed 17 compared 20 three-state systems (two controls, one disturbance, eight 0.15 s intervals) against stepwise SciPy solve_ivp DOP853 with rtol 1e−12 and atol 1e−14. Maximum absolute state discrepancy was 3.11e−15. A scalar loop over quadratic forms agreed with the vectorized cost to 3.80e−16 maximum relative error.
- `python -m pytest -q` passed 64 tests on each of Linux Python 3.11, 3.12 and 3.13. The 3.11 lower-bound environment in the [dependency audit](phase1-audit.md) passed 62 with 2 GP tests deselected by `-m "not gp"`. `uv pip check`, `ruff check .`, `ruff format --check .`, `ty check src` and `python -m build --installer uv` passed. Installed the wheel with pytest into a fresh 3.12 environment and passed all 48 Phase 2 tests without OSQP or GP extras.
- Executed the notebook via nbclient on 3.12. The known optimum ended at position 0.5 m and speed 1 m/s. A change exceeding the limit by 0.75 m/s² was rejected and only explicit application advanced simulation time.
- [Actions run 51617578140](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51617578140) at `4c8e67c` passed all nine jobs. Fast suites ran on Ubuntu and Windows Python 3.11–3.13, GP on both at 3.12 and the installed base wheel on Ubuntu 3.12. See the PR for the follow-up documentation revision.

Phase 2 merged at `da58fee`. [Main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51660522587) passed.

## Phase 3 evidence

Base `da58feeb2859360a0adc8a44aada01fb27b3b731`, branch `codex/phase3-linear-mpc`, implementation `e811192`, [PR #3](https://github.com/tanakakao/robotorchan-mpc/pull/3). No other PR was open at the start.

- [Theory, API and guide](../docs/phase3.md) describe full-space OSQP tracking with known forcing, hard state/input/change limits, optional quadratic slack penalties on inner state bands and explicit shifted primal initialization. Termination and independent feasibility remain separate.
- `python -m pytest -q tests/test_linear_mpc.py` passed 7 cases. Full input sequences agreed within 1e−6 absolute tolerance with a matching-terminal-cost Riccati recursion and independent input-only SLSQP. Checked coupled one-step inputs, positive and negative soft excursions, rejected slack, hard infeasibility, iteration exhaustion and deadline rejection. Twelve cold and shifted solves agreed within 1e−6 per input.
- [Notebook](../examples/phase3.ipynb) executed via nbclient on Linux Python 3.12, OSQP 1.1.3. Deterministic float64 scalar integrator, 1 s samples, horizon six, initial state 1, no disturbances. All 12 proposed inputs were accepted. Final state about 0.00002 versus 1 with zero input. An infeasible hard box returned no action.
- Linux CPU `python -m pytest -q` passed 71 tests per Python 3.11, 3.12 and 3.13. The 3.11 lower-bound environment with OSQP 1.1.0 passed 69 with 2 GP tests deselected via `-m "not gp"`. Ruff check and format check, `ty check src` and `python -m build --installer uv` passed. Fresh 3.12 wheel installation passed 48 base tests without OSQP and all 7 new tests after adding OSQP.
- [Actions run 51667901245](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51667901245) at `e811192` passed all nine jobs. Fast suites ran on Ubuntu and Windows Python 3.11–3.13, GP on both at 3.12 and the base wheel on Ubuntu 3.12. See the PR for the documentation follow-up.

Phase 3 merged at `dcb26a1`. [Main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51668908773) passed.

## Phase 4 evidence

Base `dcb26a1a8ca0671a3c008730b7bd2af005d8c33b`, branch `codex/phase4-nonlinear-mpc`, implementation `81e1122`, [PR #4](https://github.com/tanakakao/robotorchan-mpc/pull/4). No other PR was open at the start.

- [Theory, guide and API](../docs/phase4.md) describe discrete nonlinear transitions, forward sensitivities, explicit initial guesses and constrained SciPy SLSQP. NumPy/SciPy base unchanged.
- `python -m pytest -q tests/test_nonlinear_mpc.py` passed 6 cases. Verified objective and constraint derivatives by centered differences on two systems, direct transcription, an analytic nonlinear optimum, failures and timeout. The four-step thermal problem gave J = 1.18347140945 with maximum change violation about 1.11e−16 and no positive hard state residual.
- Independent local check using the isolated Phase 1 CasADi 3.8.2 environment on Linux 3.11. Transcribed the same thermal benchmark with four future states, four inputs, five nonnegative slacks and explicit dynamics equalities. IPOPT with tol 1e−11 and bound_relax_factor 0 agreed within 2.06e−11 maximum absolute state/input difference and 1.16e−11 objective difference. Keep this a cross-check. Adding a symbolic backend would require a separate representable model contract and is deferred.
- [Notebook](../examples/phase4.ipynb) executed via nbclient with Python 3.12. Twelve deterministic 0.25 s steps took normalized temperature from 0.3 to 0.79995 for a 0.8 target with no rejected plans.
- Linux CPU `python -m pytest -q` passed 77 per Python 3.11, 3.12 and 3.13. Lower-bound Python 3.11 passed 75 with 2 GP tests deselected via `-m "not gp"`. Ruff check and format check, `ty check src`, `python -m build --installer uv` passed. Installed wheel with pytest in a fresh 3.12 environment and passed all 54 base tests without OSQP or Torch.
- [Actions run 51671770125](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51671770125) at `81e1122` passed all nine jobs. Fast suites ran on Ubuntu and Windows Python 3.11–3.13, GP on both at 3.12 and the installed base wheel on Ubuntu 3.12. See the PR for the documentation follow-up.

Phase 4 merged at `e29516f`. [Main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51678805513) passed.

## Phase 5 evidence

Base `e29516f20c556cf9ae0f68aefdaa35e774cb71f9`, branch `codex/phase5-gp-mpc`, implementation `4143dfd`, [PR #5](https://github.com/tanakakao/robotorchan-mpc/pull/5). No other PR was open at the start.

- [Theory, API and guide](../docs/phase5.md) cover the optional CPU float64 adapter, original-unit latent predictions, delta and next-state targets, the nominal SciPy bridge and correlated linearized covariance. The Phase 1 Git and GP pins remain unchanged.
- `python -m pytest -q tests/test_gp_dynamics.py` passed 7 cases. Exact GP one-step and recursive predictions agreed with the held-out maps within 0.005 absolute error. The smaller 16-inducing-point, 100-epoch variational fit used a 0.04 bound on the normalized scale. BoTorch advised standardizing the variational fixture's raw targets. The exact increment model used both Normalize and Standardize. Torch gradcheck passed for means and joint covariances with step 1e−5. Priming variational prediction under no_grad fixed repeated backward failures without disabling gradient checks.
- Both multitask layouts recovered the analytic joint covariance for a shared random increment. The third-step covariance was 9 C. Indefinite covariance and out-of-domain predictions were rejected. No nonlinear path sampling was attempted.
- [Notebook](../examples/phase5.ipynb) executed via nbclient on 3.12 with seed 17. For x_next = 0.8 x + 0.35 u, identical horizon-three controllers started at 0.73 and completed six steps without rejection. The learned mean ended at 0.00101309 and known dynamics at 0.00097988. One deterministic example cannot establish statistical superiority.
- Linux `python -m pytest -q` passed 84 tests per Python 3.11, 3.12 and 3.13 with one standardization warning. The lower-bound 3.11 environment passed 75, skipped the Torch-dependent module and deselected 2 via `-m "not gp"`. Ruff lint and format checks, `ty check src` and `python -m build --installer uv` passed. Fresh wheel passed 54 base tests and 9 GP tests with pinned dependencies. Repository-wide `-m gp` initially failed collection without OSQP. Both GP files passed directly without OSQP, and marker selection passed after installing OSQP.
- [Actions run 51679430470](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51679430470) at `4143dfd` passed all nine jobs. Fast suites ran on Ubuntu and Windows Python 3.11–3.13, GP on both at 3.12 and the installed base wheel on Ubuntu 3.12. See the PR for the documentation follow-up.

Phase 5 merged at `f44f17c`. [Main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51680358235) passed.

## Phase 6 evidence

Base `f44f17c7d0e91e24563719fe0674a67f6818108b`, branch `codex/phase6-hybrid`, implementation `b8db020`, [PR #6](https://github.com/tanakakao/robotorchan-mpc/pull/6). No other PR was open at the start.

- [Theory and API](../docs/phase6.md) describe the additive residual, mapped covariance, physical units and upstream Gaussian calibration. No new dependencies.
- `python -m pytest -q tests/test_hybrid.py` passed 5 tests. The calibrated rate 0.18852076 per second matched independent NumPy regression within 1e−7. Conditional means and transfer variance agreed within 1e−8 L and 1e−10 L². Checked Jacobians, malformed maps, pump conversion, conserved total volume and its covariance projection. Each controller completed four matched feedback steps without rejection.
- [Notebook](../examples/phase6.ipynb) executed via nbclient on Linux Python 3.12. Training seed 17, 25 metered transfers. Evaluation seed 42, 32 held-out four-step scenarios. Tank 1 RMSE in mL with conditional 95% scenario bootstrap intervals (2,000 paired resamples, seed 43) was 9.10 [6.37, 11.54] for calibrated physics, 2.29 [1.85, 2.75] for GP-only and 2.02 [1.62, 2.41] for the hybrid. All models shared the tank balance. No general ranking is inferred.
- Linux `python -m pytest -q` passed 89 tests per Python 3.11, 3.12 and 3.13 with the existing Phase 5 variational standardization warning. Lower-bound 3.11 passed 75 with 2 modules skipped and 2 tests deselected via `-m "not gp"`. Ruff lint and format checks, `ty check src`, `python -m build --installer uv` and wheel dependency checks passed. A fresh wheel installation passed 54 base tests and 14 GP tests without OSQP.
- [Actions run 51893509643](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51893509643) at `b8db020` passed all nine jobs. Fast suites ran on Ubuntu and Windows Python 3.11–3.13, GP on both at 3.12 and the installed base wheel on Ubuntu 3.12. See the PR for the documentation follow-up.

Phase 6 merged at `96f329b`. [Main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51894816884) passed.

## Phase 7 evidence

Base `96f329b0e9091865690ab5ab4efadb77ee6a8d87`, branch `codex/phase7-risk`, implementation `20e5bc2`, [PR #7](https://github.com/tanakakao/robotorchan-mpc/pull/7). No other PR was open at the start.

- [Theory, API and guide](../docs/phase7.md) describe fixed error feedback, per-stage state/input/change margins, the disturbance model, Gaussian risk allocation and held-out evaluation. No new dependencies.
- `python -m pytest -q tests/test_uncertainty.py` passed 7 cases. Verified a projected normal quantile at variance 3, singular temporal covariance, active input and change limits, independent physical replay and infeasibility. For the integrator with K = −0.5 and disturbance radius 0.1, the radius 0.2 error box passed the invariance check. All eight three-step disturbance vertices satisfied the original bounds.
- [Notebook](../examples/phase7.ipynb) executed via nbclient on Python 3.12. All four plans were accepted. A three-step normalized integrator with exact state feedback for the tube designs used 100 design scenarios (seed 17) and 5,000 independent common held-out Gaussian paths (seed 31, standard deviation 0.08). Results below count any hard violation beyond 1e−6 per path. Exact 95% binomial intervals are conditional on each fixed policy.

| Policy | Violations / 5,000 | Rate (95% interval) | Nominal cost |
|---|---:|---:|---:|
| Open-loop nominal | 2976 | 59.52% (58.14–60.88%) | 3.0904 |
| Bounded, radius 0.1 | 321 | 6.42% (5.76–7.14%) | 3.5722 |
| Gaussian, 10% budget | 55 | 1.10% (0.83–1.43%) | 3.8017 |
| Scenario envelope | 107 | 2.14% (1.76–2.58%) | 3.7219 |

- Linux `python -m pytest -q` passed 96 tests per Python 3.11, 3.12 and 3.13 with the existing Phase 5 variational standardization warning. Lower-bound 3.11 passed 82 with 2 modules skipped and 2 tests deselected via `-m "not gp"`. Ruff lint and format checks, `ty check src`, `python -m build --installer uv` and wheel dependency checks passed. Fresh wheel passed 54 base tests and 7 new tests after installing OSQP.
- [Actions run 51895189489](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51895189489) at `20e5bc2` passed all nine jobs. Fast suites ran on Ubuntu and Windows Python 3.11–3.13, GP on both at 3.12 and the installed base wheel on Ubuntu 3.12. See the PR for the documentation follow-up.

- Phase 7 merged as `0b78da8`. [Main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51895947099) passed. The bounded design was stressed outside its support. Its results assume known initial state and do not establish general policy rankings.

## Phase 8 evidence

Base `0b78da81b2c37689fca7ce33ecb240c8ed1c5c12`, branch `codex/phase8-estimation`, implementation `28c5ec5`, [PR #8](https://github.com/tanakakao/robotorchan-mpc/pull/8). No other PR was open at the start.

- [Guide and API](../docs/phase8.md) describe the optional public robotorchan EKF adapter for controlled linear dynamics. Immutable moments, known disturbances, componentwise missingness and acquisition-order replay use only information available at each decision. MHE is deferred pending a constrained use case with an arrival cost, window and failure policy.
- `python -m pytest -q tests/test_estimation.py` passed 19 tests. Joint Gaussian conditioning independently checked both moments at five cutoffs with 1e−12 absolute and relative tolerances. Additional local stress check with NumPy seed 98 passed 250 comparisons across 50 histories with integer delays 0–4, standard normal readings and 35% independent dropout.
- [Notebook](../examples/phase8.ipynb) executed with nbclient on Python 3.12 before and after formatting. All eight nominal plans were accepted. Position uncertainty grew from 0.19612 m to 0.54402 m during the gap and reached 0.16148 m when sample 1 arrived at step 4 alongside sample 4.
- Linux `python -m pytest -q` passed 115 tests each on Python 3.11–3.13 with the existing Phase 5 BoTorch standardization warning. Lower-bound 3.11 passed 82 with 3 modules skipped and 2 tests deselected via `-m "not gp"`. `python -m build --installer uv` produced both distributions. Fresh 3.12 wheel passed 54 base tests and 19 estimation tests after adding OSQP and pinned integration dependencies. `uv pip check` passed.
- [Initial CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51896355878) caught notebook formatting. Commit `e88ea83` applied Ruff and added the guide. `ruff check .`, `ruff format --check .` and `uvx ty check src` passed locally.
- [Corrected CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51896513059) at `e88ea83` passed all nine jobs, including the Ubuntu and Windows 3.12 integration suites, six fast jobs across 3.11–3.13 and the Ubuntu distribution check. See the PR for the final evidence-only revision.

## Phase 9 evidence

Base `6404db2e79ed7dcfa711ffc61da85453970df068` on `codex/phase8-estimation`, branch `codex/phase9-adaptation`, implementation `b80671b`, [PR #9](https://github.com/tanakakao/robotorchan-mpc/pull/9). PR #8 was open with [passing CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51896787756). Review the Phase 9 diff against that branch and merge Phase 8 first.

- [Guide and API](../docs/phase9.md) document fixed-basis streaming residual updates, two-sided CUSUM and versioned snapshots. Public upstream primitives allow rejection before publication. The controller uses no training calls during optimization.
- `python -m pytest -q tests/test_adaptation.py` passed 13 tests including a scalar innovation reference, drift at different predictive variances, immutable prior solves, rejection, ordering and a 1e−15 s budget. Linux `python -m pytest -q` passed 128 on each of Python 3.11–3.13 with the existing Phase 5 BoTorch standardization warning. Lower-bound 3.11 with `-m "not gp"` passed 82 with 4 skipped and 2 deselected.
- `ruff check .`, `ruff format --check .`, `uvx ty check src` and `python -m build --installer uv` passed. An isolated Python 3.12 wheel passed 54 base tests and 13 adaptation tests after installing the pinned CPU integration and OSQP. `uv pip check` passed.
- [Notebook](../examples/phase9.ipynb) executed with nbclient, Python 3.12, Xeon Platinum 8573C, seed 39 for the GP and 91 for 12 held-out paired load paths. All 24 ten-step runs completed without solver rejection or state violations under the same five-second solve deadline. Across 120 adaptive decisions, 108 updates retained prior information and 12 discounted it. No one-second publication budget was exceeded.
- Mean post-change state RMSE was 0.222015 fixed and 0.116657 adaptive. The mean paired change was −0.105358 (approximate Student 95% interval −0.110498 to −0.100218). Mean full-run squared input sum rose from 0.421204 to 0.787527. These results describe one scalar load change with exact state observations.
- [Implementation CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51910836503) started at `b80671b`. Distribution and Windows 3.11 fast checks passed while other jobs were pending at documentation time. See PR #9 for final checks.

- PR #8 merged into main at `277f2c1` with [passing main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51918121273). PR #9 passed [all nine jobs](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51911067134) and then merged into `codex/phase8-estimation` at `989827a`. PR #10 includes this merge to bring Phase 9 into main.

## Phase 10 evidence

Branch `codex/phase10-economic` from `989827a3d4fb5090418488742f2a6d9c809ba165`, implementation `b4af4f6`, [PR #10](https://github.com/tanakakao/robotorchan-mpc/pull/10) targeting main. No PR was open at the start.

- [Theory, guide and API](../docs/phase10.md) cover signed prices on physical trajectories and terminal bounds in OSQP, SLSQP, independent plan checks and scenario replay. No new dependencies. The analytic dispatch exposed a 4.88e−6 input error at SLSQP's original objective tolerance. Pinned terminal components now use explicit equalities and a tighter 1e−13 solver tolerance. Both solvers matched (0.65, 0.35) within the original absolute test tolerance of 1e−7.
- `python -m pytest -q tests/test_economic.py` passed 15 cases, including independent derivatives, invalid schedules and infeasibility. Linux `python -m pytest -q` passed 143 tests each on Python 3.11–3.13 with the existing Phase 5 BoTorch standardization warning. Lower-bound 3.11 passed 97 with 4 modules skipped and 2 tests deselected via `-m "not gp"`.
- `ruff check .`, `ruff format --check .`, `uvx ty check src`, `python -m build --installer uv` and wheel dependency checks passed. Fresh 3.12 wheel passed 54 base tests and 15 economic tests after adding OSQP.
- [Notebook](../examples/phase10.ipynb) executed via nbclient on Linux 3.12 with NumPy 2.5.5, SciPy 1.18.1 and OSQP 1.1.3. Seed 101 generated 24 held-out paired withdrawal schedules. All 48 four-hour runs completed within per-solve deadlines of two seconds without fallback or constraint violations beyond 1e−6. Both policies delivered the same volume and restored 2 m³.
- Mean electricity plus wear was USD 1.242708 tracking and 0.709755 economic. Mean paired savings were USD 0.532953 (approximate Student 95% interval 0.521126–0.544780). Mean inventory RMSE rose from 0.014930 to 0.581315 m³.
- [Actions run 51918563933](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51918563933) at `b4af4f6` passed all nine jobs. Fast checks ran on Ubuntu and Windows 3.11–3.13, pinned integration on both at 3.12 and distribution on Ubuntu 3.12. See PR #10 for the documentation follow-up.

- PR #10 merged as `5ac3570`, including Phase 9. [Main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51919788370) passed.

## Phase 11 evidence

Base `5ac3570a8d2c0edf6e3083bad883e401e25d5dfb`, branch `codex/phase11-tuning`, implementation `418f84e`, [PR #11](https://github.com/tanakakao/robotorchan-mpc/pull/11). No other PR was open at the start.

- [Guide and API](../docs/phase11.md) cover the Q/R, integer horizon and box radius search. Public robotorchan SingleTaskGP and BoTorch discrete log expected improvement search a seeded pool of 128 mixed settings outside the OSQP loop. No new dependencies.
- `python -m pytest -q tests/test_tuning.py` passed 17 cases including independent one-step and two-step costs, equal trial counts, reproducibility, infeasible selection, deadlines and invalid domains. Linux `python -m pytest -q` passed 160 each on Python 3.11–3.13 with the existing Phase 5 BoTorch standardization warning. Lower-bound 3.11 with `-m "not gp"` passed 97 with 5 modules skipped and 2 tests deselected.
- `ruff check .`, `ruff format --check .`, `uvx ty check src`, `python -m build --installer uv` and `uv pip check` passed. An isolated Python 3.12 wheel passed 54 base tests and 17 tuning tests after adding OSQP and pinned CPU integration dependencies.
- [Notebook](../examples/phase11.ipynb) executed via nbclient on Linux Python 3.12, Xeon Platinum 8573C, OSQP 1.1.3, BoTorch 0.18.1 and Torch 2.15.0 CPU. Eight trials per method, each with five common eight-step tuning paths (seed 111), search seed 112 and 24 independent test paths (seed 113). Manual had 4 failed trials (13 violating episodes and 2 infeasible), random and Bayesian one each (one violation each). No timeouts at two seconds per solve. No fallback.
- Mean penalized test scores were 0.46292 manual, 0.49322 random and 0.87566 Bayesian. Manual and random finished 24/24. Bayesian finished 23/24. Separate replay of path 0, step 5 confirmed a disturbance of 0.099771 above the selected radius 0.097554, taking the state to 1.001819. No retuning followed. See the guide for paired intervals and the selected settings.
- [Actions run 51920189714](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51920189714) at `418f84e` passed all nine jobs. Fast checks ran on Ubuntu and Windows 3.11–3.13, integration on both at 3.12 and distribution on Ubuntu 3.12. See PR #11 for the documentation follow-up.

- PR #11 merged as `54ec061` after [all nine checks](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51920566079) passed. The Bayesian winner's held-out state violation remains a limitation of that experiment.

## Phase 12 evidence

Base `54ec061c4a675b7dd5895af3912e24c13106527a`, branch `codex/phase12-monitoring`, implementation `622c404`, [PR #12](https://github.com/tanakakao/robotorchan-mpc/pull/12). No other PR was open at the start.

- [Guide and API](../docs/phase12.md) cover the decision clock, support, abstention, hysteresis, fallback provenance and full-horizon feasibility checks. `uv pip install -r requirements-anomaly.txt` installed robotorchan-anomaly 0.2.0 at `13f03cda14f3388636d4e3c33cc4991ff4855247`. The base install stays unchanged. Fast CI now includes the optional integration.
- `python -m pytest -q tests/test_monitoring.py` passed 18 cases including ties, unsupported and late scores, event recovery, solver failure, terminal restrictions, infeasible alternatives and replay of actual applied inputs. Linux `python -m pytest -q` passed 178 tests each on Python 3.11–3.13 with the existing Phase 5 standardization warning. Lower-bound 3.11 passed 115 with 5 skipped and 2 deselected via `-m "not gp"`.
- `ruff check .`, `ruff format --check .`, `uvx ty check src`, `python -m build --installer uv` and wheel dependency checks passed. The isolated 3.12 wheel passed 54 base tests and 18 monitoring tests after adding OSQP and the pinned anomaly integration.
- [Notebook](../examples/phase12.ipynb) executed via nbclient on Linux Python 3.12, Xeon Platinum 8573C and OSQP 1.1.3. Deterministic motor replay produced 7 normal decisions, 3 alerts and 3 abstentions. All 13 nominal solves succeeded within their two-second deadline. The explicit policy selected 4 nominal and 9 checked ramp actions. Independent replay found no physical state, input or change violations above 1e−6.
- An isolated false positive at 1 s triggered one ramp step. With no alternative supplied, the same replay stopped at 1 s without an action. Bias at 4 s opened an event at 5 s. Missing, delayed and unsupported diagnostics interrupted recovery. Three consecutive normal readings closed the event at 12 s.
- [Actions run 51922635479](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51922635479) at `622c404` passed all nine jobs. The anomaly integration ran on Ubuntu and Windows 3.11–3.13, GP on both at 3.12 and base distribution checks on Ubuntu 3.12. See PR #12 for the documentation follow-up.

- PR #12 merged at `bbbd3a4` with [passing main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51930139410). Its simulation relies on a trustworthy primary sensor.

## Phase 13 evidence

Base `bbbd3a4cddbe66c215fc882a05974452838ce4b4`, branch `codex/phase13-information`, implementation `6453c64`, [PR #13](https://github.com/tanakakao/robotorchan-mpc/pull/13). No other PR was open at the start.

- [Theory, guide and API](../docs/phase13.md) document finite-sequence enumeration, first-step and joint information in nats via public robotorchan qGaussianParameterInformationGain, and gain updates using the Phase 8 filter. No dependency changes.
- `python -m pytest -q tests/test_information.py` passed 15 tests including independent log determinant and posterior checks at 1e−12, exact finite-set comparisons, invalid domains, deadline rejection, causal learning and actual state violations. Linux `python -m pytest -q` passed 193 on each of Python 3.11–3.13 with the existing Phase 5 BoTorch standardization warning. Lower-bound 3.11 passed 115 with 6 skipped and 2 deselected via `-m "not gp"`.
- `ruff check .`, `ruff format --check .`, `uvx ty check src`, `python -m build --installer uv` and wheel dependency checks passed. A fresh Python 3.12 wheel passed 54 base tests and 15 information tests after adding the pinned CPU integration.
- [Notebook](../examples/phase13.ipynb) executed via nbclient on Linux 3.12, Xeon Platinum 8573C and Torch 2.15.0 CPU. Seed 131 generated 32 paired ten-step paths. Both controllers learned from their own applied inputs and searched nine sequences per decision. All 64 runs completed without timeouts, fallback or state, input or rate violations beyond 1e−6.
- At information weights 0 and 0.16 respectively, mean absolute gain error at 3 s was 0.193182 and 0.038277, final fixed-probe RMSE 0.014887 and 0.010788, and cumulative cost 0.286973 and 0.444816. The paired mean one-step RMSE change was −0.001617 (approximate 95% Student interval −0.004626 to 0.001392). See the guide for the complete comparison.
- [Actions run 51930566188](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51930566188) at `6453c64` passed all nine jobs. Fast checks ran on Ubuntu and Windows 3.11–3.13, the pinned integration including Phase 13 on both at 3.12 and base distribution checks on Ubuntu 3.12. See PR #13 for the documentation follow-up.

- PR #13 merged at `ef02e48` with [passing main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51931338505). Its information reward remains approximate.

## Phase 14 evidence

Base `ef02e4879dcfe9c50c679920943cba99e046c408`, branch `codex/phase14-virtual-plant`, implementation `daab445`, [PR #14](https://github.com/tanakakao/robotorchan-mpc/pull/14). No other PR was open at the start.

- [Guide and API](../docs/phase14.md) pair a base DC motor with Phase 8 estimation and Phase 3 MPC. The [twin audit and probe](phase14-twin-audit.md) confirmed a nonzero split-response discrepancy with public fixed-speed calls. The upstream experiment supports internal scheduled faults but exposes no stateful controlled continuation. No new dependency or upstream change was needed.
- `python -m pytest -q tests/test_virtual_motor.py tests/test_motor_example.py` passed 16 tests including independent ODE integration, reset and noise replay, delayed sensor timing, prefix isolation, actuator failure and timeout. Linux `python -m pytest -q` passed 209 tests each on Python 3.11–3.13 with the existing Phase 5 BoTorch standardization warning. Lower-bound 3.11 passed 128 with 7 skipped and 2 deselected via `-m "not gp"`.
- `uvx ty check src`, `python -m build --installer uv` and wheel dependency checks passed. An isolated Python 3.12 wheel passed 67 base tests including motor dynamics and 3 additional closed-loop tests after installing the pinned CPU integration and OSQP.
- [Notebook](../examples/phase14.ipynb) ran via nbclient on Linux Python 3.12, Xeon Platinum 8573C, OSQP 1.1.3. A 10 V development case became infeasible near the 9 A current limit. The matched comparison used 8 V in both arms. Seeds 142–149 gave 16 complete 24-step paths with no two-second solve timeouts or physical violations. Mean speed estimation RMSE rose from 0.027479 to 0.053610 rad/s. Mean tracking RMSE rose from 6.233912 to 6.236974 rad/s including startup.
- A separate seed 141 stress case started partial drive loss at tick 12. The delivered voltage changed by −4.1933 V against a 3 V limit. The replay recorded the violation and stopped. No fallback was applied.
- [Initial Actions run](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51931892369) flagged formatting in the audit code block added after the initial local checks. The documentation follow-up formats the probe and reruns Ruff lint and format checks. See the PR for the corrected CI revision.

- Limits include known loads, immediate voltage telemetry, simplified motor dynamics, a nominal estimator and retrospective violation checks.
- [Corrected PR checks](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51932083607) passed. PR #14 merged at `72f7456` with [passing main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51934113413).

## Phase 15 evidence

Base `72f745660b750c53ff5aeaae9b9489631382fd4b`, branch `codex/phase15-release-audit`, implementation `af50567`, [PR #15](https://github.com/tanakakao/robotorchan-mpc/pull/15). No other PR was open at the start.

- [Guide](../docs/phase15.md), [example](../examples/phase15.ipynb), [audit and decisions](phase15-audit.md). Two runs of `python -m robotorchan_mpc.benchmark` agreed on every non-timing field. All 144 paths completed. OSQP and SLSQP mean costs differed by less than 2.1e−7 on each plant.
- `python -m pytest -q tests/test_benchmark.py` passed 5 tests. `python -m pytest -q tests/test_release.py` passed 3. Linux `python -m pytest -q` passed 217 each on Python 3.11–3.13 with the existing Phase 5 BoTorch standardization warning. Python 3.11 with NumPy 1.26.0, SciPy 1.11.4 and OSQP 1.1.0 passed 136 via `-m "not gp"` with 7 skipped and 2 deselected.
- Linux Python 3.12 executed examples 1–14 with `python scripts/check_notebooks.py` and the new example separately via nbclient. All 15 executed without errors. Ruff lint, format and `uvx ty check src` passed.
- `python -m build --installer uv` and `uvx twine check dist/*` passed. Wheel and sdist each included all 27 source modules. Separate Python 3.12 environments installed each archive with pytest and passed 67 base tests before installing OSQP. Each passed `uv pip check` and the five benchmark tests with OSQP.
- [Actions run 51934776203](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51934776203) passed all 14 jobs at `af50567`, including fast and pinned GP checks on Ubuntu and Windows Python 3.11–3.13 and separate archive installs on Ubuntu 3.12. See PR #15 for the final documentation revision.

## Limitations and next action

PR #15 merged at `cbd9181` with [passing main CI](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51936180444). See the [release decision](phase15-audit.md#release-decision). Some external sources remain unverified. Research and simulation only, with no real-time, stability, safety or recursive feasibility guarantee.
