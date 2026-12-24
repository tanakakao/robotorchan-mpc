# Phase 1 audit and backend decision

Evidence from 2026-12-24 UTC. See [numerical derivations and API](../docs/phase1.md), [reproduction commands](../README.md) and [CI record](implementation-status.md). License names below identify project licenses from the checked-out LICENSE files or distribution metadata. Binary bundles can have additional notices. No license has been assigned to this project pending owner approval.

## Upstream snapshots

`git ls-remote` and shallow checkouts agreed on the following heads. The PyPI JSON endpoints for all three names returned 404 at audit time. Only the first repository is needed to reproduce the GP tests. Git pins keep the unpublished source explicit and out of base wheel metadata.

| Repository, version and commit | License and requirements | Linux CPU observations |
|---|---|---|
| [robotorchan 0.1.0](https://github.com/tanakakao/robotorchan/tree/250630bf7b13c1fa89568957f16c52c0c5fa761e) | BSD-3-Clause, Python ≥3.11, Torch ≥2.4 and <2.16, BoTorch ≥0.18.1 and <0.19 | Installed via [requirements-gp.txt](../requirements-gp.txt), exercised on 3.11–3.13. PyPI's BoTorch 0.19.0 is outside that range. |
| [robotorchan-anomaly 0.2.0](https://github.com/tanakakao/robotorchan-anomaly/tree/13f03cda14f3388636d4e3c33cc4991ff4855247) | BSD-3-Clause, Python ≥3.11, NumPy ≥1.26 | Separate 3.12 environment. RankCalibrator at alpha 0.25 fitted to [0,1,2] returned p-values [0.5,0.25,NaN] for [2,3,NaN]. These describe normal-reference rarity, never fault probabilities. |
| [robotorchan-twin 0.1.0](https://github.com/tanakakao/robotorchan-twin/tree/76905011ec47fe708832f7bb887f8ed0674ca55d) | MIT, Python ≥3.11, NumPy ≥1.26, SciPy ≥1.11, ROSS ≥2.3 and <2.4, Plotly <7 | Separate 3.12 environment with ROSS 2.3.0 and Plotly 6.9.0. Upstream `python examples/vibration.py --node 2 --direction x` produced CSV and RMS 0.0365449 m/s² with the HEOS fallback warning (REFPROP absent). Fixed-speed response provides no evidence of a controlled transient step. |

### Core API findings

- `robotorchan.models.SingleTaskGP.fit()` and the public BoTorch posterior preserve input gradients through output standardization in the tested two-output example. The separate outputs are independent, so the fit supplies no learned cross-output dependence. ModelListGP was import-checked only.
- `models.temporal.GPStateSpaceModel.transition` is decorated with no_grad and samples marginal transitions with explicit process variance. Its source documents a Markov approximation. It cannot provide the differentiable shared-function trajectory assumed by some controllers.
- `physics.PhysicalLinearDynamics` represents a continuous SDE without a control matrix. For zero drift and diffusion intensity 2 the tested 0.25 s transition was 1 with integrated variance 0.5. `physics.physical_rollout` accepted forcing via an RHS closure. For constant force 0.4 and initial state 1, RK4 gave [1, 1.1, 1.4] at [0, 0.25, 1] s and final derivative 1 with respect to force. No discontinuous input schedule was tested.
- Import checks only for later phases covered physical transition/trajectory, Gaussian calibration, sequential discrepancy update, EKF and ensemble assimilation in `physics`, Kalman and particle filters and recursive forecast in `temporal`, Matérn state space and streaming updates in `models.temporal`, uncertainty propagation, threshold probability and functional variance reduction in `uq`, and `optim.optimize_acqf`. Control conditioning, filtering and online mutation contracts still need phase-specific tests. Reserve acquisition optimization for outer-loop tuning.

## Compatibility and choice

Use Hatchling for src-layout wheel and sdist builds, consistent with upstream. NumPy and SciPy are the only direct base dependencies. Keep OSQP in the **qp** extra while general dynamics and the reference path can operate without it. Install the GP stack separately. The source pin and tested CPU wheels constrain this integration more tightly than upstream metadata.

| Linux x86-64 CPython | NumPy / SciPy / OSQP | Evidence |
|---|---|---|
| 3.11.18 | 1.26.0 / 1.11.4 / 1.1.0 | Lower bounds, QP suite only. Avoid the yanked SciPy 1.11.0 release. |
| 3.11.18 | 2.4.6 / 1.17.1 / 1.1.3 | Full suite |
| 3.12.14, 3.13.5 | 2.5.5 / 1.18.1 / 1.1.3 | Full suite |

NumPy and SciPy use BSD-3-Clause with separate bundled licenses. Full runs used Torch 2.15.0+cpu (BSD-style core, additional bundled licenses), BoTorch 0.18.1, GPyTorch 1.15.2 and linear-operator 0.6.2 (MIT). The Windows CI matrix covers fast tests on 3.11–3.13 and GP on 3.12. No claim for other Windows GP combinations, accelerator builds or all versions satisfying metadata.

| Candidate | Evidence and decision |
|---|---|
| [OSQP](https://github.com/osqp/osqp/blob/01572ae068e9ce9ca723cf8223548ade1ff7acc29/docs/examples/mpc.rst), Apache-2.0 | Select for convex QPs. The official sparse state/input formulation gives explicit dynamics and boxes. The reduced two-step case permits an analytic optimum and an infeasible case. No Torch autodiff through the solve is assumed. |
| SciPy SLSQP | Select as numerical reference. Input-only elimination with nonnegative inequality callbacks matched the analytic solution. Suitable for small smooth NLP experiments. A future Torch bridge needs explicit gradients and dtype/device handling. |
| [CasADi](https://pypi.org/project/casadi/3.8.2/) 3.8.2 and [do-mpc](https://pypi.org/project/do-mpc/5.1.2/) 5.1.2, LGPL-3.0-or-later and LGPL-3.0 respectively | Installed in isolated Linux Python 3.11. do-mpc imported with optional feature warnings. CasADi IPOPT on the same condensed cost, input bounds and cumulative state bounds returned (−0.5, −0.25), J = 0.3125. Defer symbolic integration until Phase 4. A CasADi expression graph requires a representable model. No automatic conversion of the fitted GP or do-mpc controller execution was verified. |
| [acados](https://github.com/acados/acados/tree/94e3cd8457e4a83c3346897e712ed4f5df52407b), BSD-2-Clause core | Source review only. Native solver build, code generation and dependency licensing require a separate integration and timing study. No current real-time requirement. |
| [safe-control-gym](https://github.com/utiasDSL/safe-control-gym/tree/6b5391d014f36fdfa0f9d22d92c77387e5274308), MIT | Source review only. Useful as a research comparator. PyBullet, symbolic dynamics and a large dependency set including Mosek warrant an isolated benchmark environment. |

Windows installation of deferred backends remains untested. The official hosted documentation and arXiv endpoints returned proxy 403. The OSQP example was read in the official source tree. The [safe-control-gym GP MPC implementation](https://github.com/utiasDSL/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/controllers/mpc/gp_mpc.py) combines a symbolic prior with a GP mean and separate constraint tightening. Primary literature verification remains open, so no paper-derived guarantee or bibliographic claim is made.

## Timing observations

Intel Xeon Platinum 8573C, Linux CPython 3.12, float64, OMP_NUM_THREADS and OPENBLAS_NUM_THREADS set to 1, Torch seed 17. One untimed warmup followed by 100 calls timed with perf_counter. No failures or configured deadline. The QP includes construction, setup, solve and validation. The fixed-query GP call includes latent posterior evaluation, next-velocity mean gradient and finiteness check. Fitting took 0.441 s once and was excluded from those calls.

| Scope | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| solve_qp() | 0.619 | 0.958 | 1.126 |
| GP query and gradient | 2.153 | 3.549 | 5.399 |

These describe one shared machine session. They do not establish comparative performance or deadline guarantees.
