# Implementation status

Last updated 2026-12-24 UTC.

| Phase | Gate verdict |
|---|---|
| 1 Research and PoC | Ready for review in [PR #1](https://github.com/tanakakao/robotorchan-mpc/pull/1) |
| 2–15 | Not started |

## Phase 1 evidence

Base `04541c0d09579ba51b06ea8274c6e22407520ea9`, branch `codex/phase1-poc`. The initial PR and Actions lists were empty. Commit `67f1799` adds the research package, tests and notebook. Commit `3d95806` adds CI. This evidence entry is a documentation follow-up in the same PR.

- [Audit and decisions](phase1-audit.md) records pinned upstream revisions, licenses, runtime probes, backend tradeoffs, dependency matrix and timing scope. NumPy/SciPy base, OSQP extra, separate Git-pinned CPU integration. Hatchling builds the package.
- From the checkout, `uv pip install -e ".[dev,qp]"`, `uv pip install --torch-backend cpu torch==2.15.0`, `uv pip install -r requirements-gp.txt` and `uv pip check` succeeded in the 3.12 environment. Also installed non-editable builds in 3.11 and 3.13 environments.
- `python -m pytest -q tests/test_qp.py` passed 14 tests. `python -m pytest -q -m gp` passed 2 with 14 deselected. Full `python -m pytest -q` passed 16 per Linux Python 3.11, 3.12 and 3.13. The 3.11 lower-bound run with `-m "not gp"` passed 14 with 2 deselected.
- `python -m robotorchan_mpc.qp_probe` gave J = 0.3125, U = (−0.5, −0.25), matching both analytic and SLSQP solutions. Infeasible and malformed results were rejected. `python -m robotorchan_mpc.gp_probe` gave latent mean (0.439855, 0.390708) and next-velocity input derivative 0.111693 (target 0.11). Finite differences passed for both mean and variance. [Notebook](../examples/phase1.ipynb) executed with nbclient and a 3.12 kernel. [Guide](../docs/phase1.md) covers equations, tolerances and signatures.
- `ruff check .`, `ruff format --check .` and `python -m build --installer uv` passed. Installed the wheel in an empty 3.12 environment, imported the base without Torch, robotorchan or OSQP, added the qp extra and reproduced the QP result.
- [Actions run 51615624377](https://github.com/tanakakao/robotorchan-mpc/actions/runs/51615624377) passed all nine jobs at `3d95806`. Fast checks ran on Ubuntu and Windows 3.11–3.13, the separate GP jobs on both at 3.12, and distribution checks on Ubuntu 3.12. Check the PR for subsequent documentation revisions.

## Limitations and next action

No installed controller, closed loop, fallback, trajectory uncertainty or live deployment. Symbolic, real-time, monitoring and twin integrations are deferred. Hosted reference access was limited, so primary literature verification is still needed before making theory claims. Windows GP 3.11 and 3.13 were not run. Project license approval remains with the owner before distribution.

Review Phase 1. After approval, Phase 2 defines discrete-time dynamics, costs, constraints, solver results and separate plant/controller contracts, with analytic rollout and discretization tests.
