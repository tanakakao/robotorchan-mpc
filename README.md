# robotorchan-mpc

Learning-based model predictive control and Bayesian control optimization.

**Phase 1 research preview.** Two offline numerical probes are available. There is no MPC controller, fallback policy or live equipment interface.

This independent extension is intended to combine conventional MPC with Gaussian processes, physical models, uncertainty quantification, adaptive learning and Bayesian controller tuning. Related projects: [robotorchan](https://github.com/tanakakao/robotorchan), [robotorchan-anomaly](https://github.com/tanakakao/robotorchan-anomaly), [robotorchan-twin](https://github.com/tanakakao/robotorchan-twin).

## Run from a checkout

Use a fresh CPU environment (Python 3.11–3.13). The base install, `python -m pip install .`, needs only NumPy and SciPy. From the repository root, install the QP and development extras for the fast checks.

```sh
python -m pip install -e ".[qp,dev]"
python -m robotorchan_mpc.qp_probe
python -m pytest -q -m "not gp"
ruff check .
ruff format --check .
python -m build
```

The two-step integrator should give inputs near −0.5 and −0.25 with objective 0.3125. To also fit the independent GP example, install the CPU wheel first and then the pinned integration (requires Git and GitHub access).

```sh
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-gp.txt
python -m pip check
python -m robotorchan_mpc.gp_probe
python -m pytest -q
```

See the [derivations, guide and API](docs/phase1.md), [backend and dependency audit](docs-internal/phase1-audit.md) and [executable notebook](examples/phase1.ipynb). For the notebook, install `jupyterlab` in the same environment and open it with `jupyter lab examples/phase1.ipynb`.

Research and simulation only. A successful probe gives no stability, safety, feasibility over future solves or real-time guarantee.

## Development

- [Development plan](docs-internal/development-plan.md)
- [Architecture](docs-internal/architecture.md)
- [Numerical contracts](docs-internal/numerical-contracts.md)
- [Phase acceptance criteria](docs-internal/phase-completion-criteria.md)
- [Implementation status](docs-internal/implementation-status.md)
- [Agent instructions](AGENTS.md)
