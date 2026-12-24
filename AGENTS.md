# AGENTS.md — robotorchan-mpc

## Mission and scope
Develop a research-grade learning-based MPC extension. Read `docs-internal/development-plan.md`, `architecture.md`, `numerical-contracts.md`, `phase-completion-criteria.md`, and `implementation-status.md` before changing code. These files are the project source of truth; record approved deviations there. Do not implement later phases prematurely or claim an unimplemented feature is available.

## Workflow
- Inspect current HEAD, working tree, open PRs and available CI evidence. Preserve user changes. Never force-push, reset unrelated changes, or merge without explicit authorization.
- Implement the next approved phase in a coherent change set. Include code, independent numerical tests, documentation and runnable examples as appropriate. Do not stop at an audit or plan when implementation was requested. If blocked, deliver useful partial work and identify the exact blocker.
- Prefer one PR per coherent phase; split only for substantive technical reasons. Fix lint/format failures together where practical. Run targeted tests first, then relevant full suite, lint, format and build checks before reporting. Do not claim tests ran if they did not.
- Record commands, actual results, commit/PR identifiers, limitations, remaining work and next phase in implementation-status.md. Distinguish local success, CI success and phase completion. Do not weaken tests or tolerances merely to obtain green CI.

## Design
- Reuse public APIs of robotorchan, PyTorch, BoTorch, GPyTorch and solver libraries. No monkey patches or reliance on upstream private implementation unless explicitly approved, documented and tested.
- Prefer direct constructors and composable functions. Add wrappers only for a real semantic boundary. Avoid duplicate GP, filter, optimizer, calibration, or UQ implementations. Keep MPC trajectory optimization separate from BO acquisition optimization.
- Base install should be lightweight (NumPy/SciPy; OSQP decision in Phase 1). GP, CasADi, acados, visualization, anomaly and twin are optional integrations. Keep dependency constraints compatible with upstream; do not assume unreleased PyPI packages exist. Use pinned Git commits for integration CI until distributions are available. No cyclic dependencies.
- Support Python 3.11–3.13 and Linux/Windows CPU as targets; verify actual supported matrix. Ruff line length 100, src layout, type hints, clear docstrings. Introduce modules only when needed. Keep numerical code deterministic when seeded; do not silently move devices or cast dtype.

## Scientific and safety requirements
- Distinguish state/observation, process/measurement noise, epistemic uncertainty, marginal/joint trajectories, optimization success/feasibility, and simulated/real safety. No claims of stability, recursive feasibility, chance constraint satisfaction or real-time safety without stated assumptions and evidence.
- Independently validate returned plans, dynamics residuals, state/input/rate constraints and finite values. Solver failure, timeout or infeasible plan must not silently return an actionable command. Explicit fallback is application-defined and verified separately. Research/simulation only; no direct live actuator deployment.
- GP posterior mean rollout, local Gaussian approximations and correlated function draws are different methods. Label approximations; do not silently assume independent GP errors across time. Preserve units, transforms and gradient paths. No future data leakage in learning, calibration or tuning.
- Benchmark with matched conditions, seeds and budgets, held-out evaluation and uncertainty intervals. Report failures and deadlines, not just successful trajectories. Do not tune on test scenarios.

## Documentation
Theory: definitions, derivations, assumptions. Guide: actual implementation mapping and rationale. API: signatures and contracts. Notebooks: executable examples. Tests: verification. Keep navigation and public exports aligned. Use English identifiers, Japanese or English explanations consistently within each document. Update README/CHANGELOG when public functionality changes.
