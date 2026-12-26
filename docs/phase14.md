# Phase 14 · A controlled virtual motor

## Physical model

The local plant has shaft speed $\omega$ in rad/s and armature current $i$
in A. Its electrical and mechanical equations are

$$
J\dot\omega=K_t i-b\omega-\tau_L,\qquad
L\dot i=v-Ri-K_e\omega.
$$

| Parameter | Value |
|---|---|
| Inertia J | 0.02 kg m² |
| Viscous friction b | 0.02 N m s/rad |
| Torque constant Kt | 0.1 N m/A |
| Back EMF constant Ke | 0.1 V s/rad |
| Inductance L | 0.05 H |
| Resistance R | 1 Ω |

The delivered voltage $v$ and opposing torque $\tau_L$ are held constant per
interval. `motor_model(dt=0.05)` uses the existing augmented matrix exponential
to discretize both inputs exactly for this linear model. State carries over
between intervals, including during load and actuator changes. The
[plant tests](../tests/test_virtual_motor.py) compare successive steps with
independent SciPy integration of the physical equations to 1e−11 absolute
tolerance over a short trajectory.

## Simulation API

The base package contains `robotorchan_mpc.virtual_motor`.

- `VirtualMotor(seed=..., dt=0.05, speed=Sensor(1, 1, 0.1), current=Sensor(2, 0, 0.03))`
  starts at rest. Time in seconds is the integer `tick` times dt. `state`
  gives a copy of the true state for evaluation.
- `Sensor(period, delay, noise_std)` samples at tick zero and each integer
  multiple of period. Independent Gaussian errors use the channel's own
  units. Both draws are generated from seed and acquisition tick, even for
  skipped readings. Changing dropout leaves other noise draws aligned.
- `readings` is the immutable tuple delivered at the current tick. A
  `Reading` carries channel, acquired tick, available tick and value.
  Repeated access gives the same arrivals. A late reading retains its original
  value. Nothing is delivered for a dropped sample.
- `step(command, load=0., fault=MotorFault())` applies the interval and returns
  the **delivered** voltage. Internally, voltage is command times
  `MotorFault.drive` in [0, 1]. The speed bias in rad/s and `drop_speed`
  affect the acquisition at the **end** of that interval. Dropping takes
  precedence over bias. Earlier queued readings survive. The standalone
  plant imposes no controller-specific bounds or clipping.
- `reset(initial=None)` clears pending readings, restarts the original noise
  stream and acquires tick zero. A supplied initial state must be a finite
  NumPy float64 vector of length two.

## Closed-loop replay

Install the qp extra and [pinned CPU integration](../README.md#development-checks-and-phase-1-probes).
Use `run_motor(loads, faults, seed=..., deadline_seconds=2.0)` from
`robotorchan_mpc.motor_example`. Supply a nonempty float64 vector of announced
load torques and one MotorFault per interval.

At tick k, process only delivered samples. The [Phase 8 estimator](phase8.md)
replays from the fixed zero prior mean, inserting measurements in their original
rows. Its diagonal prior variances are (0.1, 0.01), discrete process variances
(1e−4, 1e−5) and measurement variances (0.1², 0.03²) in squared state units.
Process noise is an observer assumption. The plant itself has deterministic
dynamics. The estimator receives past applied voltages and loads. It has no
access to the fault schedule or true state.

The controller uses the estimated state, actual previous voltage and up to
six announced load steps. The horizon shrinks near the end. The reference
is (15 rad/s, 0 A), input reference zero, Q = diag(1, 0.01),
P = diag(2, 0.01), R = 0.02. The unscaled quadratic weights multiply errors
in physical units. Limits are ±25 rad/s, ±9 A, ±8 V and ±3 V per step.
In an initial development run a 10 V ceiling pushed current close to 9 A,
and an estimated state made the next problem infeasible. Both comparison arms
use 8 V for headroom.

`Replay.decisions` records the arrivals, estimate, plan with model version,
time, solver diagnostics and proposed action, applied voltage, torque and fault.
`Replay.states` includes the initial and every reached state. `final_readings`
contains arrivals at the stopping tick. A rejected plan advances no interval.
After actuation the simulator checks actual bounds and stops on a violation,
retaining the violating sample. This detects an excursion after it happens.
No automatic recovery or physical safety guarantee is implied.

## Evidence and limits

The [notebook](../examples/phase14.ipynb) adds a 0.025 N m load at tick 9,
biases speed acquisitions 8–10 by 0.6 rad/s, drops acquisitions 11–12 and
reduces drive delivery to 75% on intervals 15–19. Each path lasts 24 intervals
(1.2 s). Eight matched noise seeds 142–149 yielded 16 completed paths.

| Mean path metric | Healthy | Faults | Paired change, approximate 95% Student interval |
|---|---:|---:|---:|
| Speed tracking RMSE (rad/s) | 6.233912 | 6.236974 | +0.003062 [0.002916, 0.003208] |
| Speed estimation RMSE (rad/s) | 0.027479 | 0.053610 | +0.026131 [0.016276, 0.035987] |
| Peak absolute current (A) | 7.417045 | 7.417045 | 0 in every pair |

Tracking includes startup from rest. Intervals describe variation in sensor
noise under one schedule. Moving drive loss to tick 12 with seed 141 reduced
the previous 7.7733 V to 3.5800 V despite a valid 4.7733 V request. The replay
stopped on the 4.1933 V change. The [closed-loop tests](../tests/test_motor_example.py)
also cover timeout, causal availability and complete drive loss.

This study assumes immediate voltage telemetry, known loads and a shared
nominal motor model. The [upstream audit](../docs-internal/phase14-twin-audit.md)
explains why fixed-speed vibration runs cannot supply this control loop.
No ROSS runtime or upstream modification is required.
