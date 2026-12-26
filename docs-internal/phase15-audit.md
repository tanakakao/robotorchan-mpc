# Phase 15 release audit

## Scope and evidence

The [protocol and API](../docs/phase15.md) and [measured report](../benchmarks/phase15.json) cover a double integrator, a damped spring and an upright linearization. This is a cross-library solver comparison within one MPC package. The two optimizers share problem contracts and plan validation. The [one-step test](../tests/test_benchmark.py) supplies a separate analytic reference.

On 2026-12-26 the archived run used an Intel Xeon Platinum 8573C, Linux x86-64, Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1 and OSQP 1.1.3 with OMP and OpenBLAS thread counts set to one. The source is commit `af50567`. A preliminary run overlapped notebook execution. We repeated it without the notebook load and archived the second run. Results matched exactly after removing latency quantiles.

| Plant | Mean OSQP cost | Mean SLSQP minus OSQP | Mean clipped LQR minus OSQP |
|---|---:|---:|---:|
| Double integrator | 2.100659 | −2.09e−7 | 0.050208 |
| Spring | 1.700566 | −6.01e−9 | 0.003695 |
| Upright | 2.634568 | −1.22e−7 | 0.022560 |

All nine arms completed 16 paths each, with zero violations, fallback uses or deadline misses in 1,440 decisions. The JSON includes paired uncertainty intervals. Tiny observed differences do not establish solver equivalence. Timing quantiles are descriptive and sensitive to contention.

The remaining portfolio uses different plants and objectives. Do not pool their scores.

| Question | Evidence | Boundary |
|---|---|---|
| Nonlinear thermal process | [Thermal tracking](../docs/phase4.md) | Heat loss model. No chemical CSTR kinetics |
| Predictive uncertainty and model choice | [GP](../docs/phase5.md), [coupled tanks](../docs/phase6.md) | Physics, learned and hybrid models. Mean control and prediction checks |
| Caution and partial sensing | [Feedback tubes](../docs/phase7.md), [estimation](../docs/phase8.md) | Linear disturbance assumptions only |
| Adaptation and costs | [Drift](../docs/phase9.md), [pump](../docs/phase10.md) | Separate simulations and score units |
| Learning budget | [Manual, random and BO](../docs/phase11.md), [information](../docs/phase13.md) | Offline search and finite-action gain learning |
| Faults and recovery | [Monitoring](../docs/phase12.md), [motor](../docs/phase14.md) | Simulated telemetry and checked fallback |

Use the full-state LQR reference here. A PID comparison would require a separate tuning panel and anti-windup specification. Cautious GP control remains deferred pending correlated uncertainty propagation and validation. Linear tightening cannot establish GP trajectory risk. The [backend audit](phase1-audit.md) records the optional symbolic and external framework decisions. No new dependency on a second MPC framework. Primary literature verification remains open.

## Installation and public surface

The ten top-level names remain the base [prediction and controller contracts](../docs/phase2.md). See [economic extensions](../docs/phase10.md) for additional cost and terminal arguments. Import concrete controllers and optional integrations from their documented modules. NumPy and SciPy suffice for the base and virtual plant. OSQP requires qp. The pinned Git dependencies for GP and anomaly workflows require network access and Git. The [checkout instructions](../README.md#development-checks-and-phase-1-probes) install both in sequence.

For the complete notebook replay, follow both checkout installation blocks, then run the following from the repository root in the same environment with its Python kernel.

```sh
python -m pip install -e ".[notebooks]"
python scripts/check_notebooks.py
```

[Release tests](../tests/test_release.py) check top-level exports, guide and notebook navigation, relative inline links and current heading anchors. External sites and historical run URLs are outside the offline check. CI separates fast and pinned CPU tests on Ubuntu and Windows for Python 3.11–3.13. The distribution jobs install wheel and source archive independently on Ubuntu 3.12.

The API review corrected the Phase 2 signatures for price arrays, slack and additional horizon options and linked both solver derivations to the economic extensions. The two PyPI project links in the backend audit returned HTTP 200. The network proxy denied the arXiv, acados, OSQP, CasADi and do-mpc sites with HTTP 403 on both attempts. Their destination status is unknown.

## Release decision

Keep 0.1.0.dev0 for research. Publication is blocked pending owner approval of licensing (BSD-3-Clause is proposed), release scope and version. Confirm redistribution terms, add approved license metadata and text, review outstanding scientific limitations, rebuild and recheck the selected revision before any tag or upload. No safety certification or real-time guarantee.
