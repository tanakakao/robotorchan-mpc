# Implementation status

Last updated 2026-12-24 UTC.

| Phase | Gate verdict |
|---|---|
| 1 Research and PoC | Merged in [PR #1](https://github.com/tanakakao/robotorchan-mpc/pull/1) |
| 2 Linear prediction and contracts | Ready for review in [PR #2](https://github.com/tanakakao/robotorchan-mpc/pull/2) |
| 3–15 | Not started |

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

## Limitations and next action

Phase 2 covers fixed-period LTI models and explicit forcing. A feasible plan does not establish optimality, recursive feasibility or safety. There is no general controller implementation, fallback, measurement model, trajectory uncertainty or live deployment. Primary literature verification and owner approval of the project license remain open. Windows GP runs are limited to Python 3.12.

Review Phase 2. After approval, Phase 3 implements linear MPC via OSQP, including tracking, rate and soft constraints, warm starts, failure handling and closed-loop comparisons with independent references.
