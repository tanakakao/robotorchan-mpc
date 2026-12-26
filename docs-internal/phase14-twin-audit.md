# Phase 14 · Rotor simulation capability audit

Checked [robotorchan-twin 0.1.0](https://github.com/tanakakao/robotorchan-twin/tree/76905011ec47fe708832f7bb887f8ed0674ca55d)
at commit `76905011ec47fe708832f7bb887f8ed0674ca55d` on 2026-12-26.
The audited checkout and remote HEAD matched. The Phase 1 isolated Python
3.12 installation used ROSS 2.3.0. Import emitted a CoolProp HEOS fallback
warning because REFPROP was unavailable.

## Findings

- [time_response](https://github.com/tanakakao/robotorchan-twin/blob/76905011ec47fe708832f7bb887f8ed0674ca55d/src/robotorchan_twin/simulation.py#L98)
  accepts a rotor, fixed rpm, a time grid starting at zero and generalized
  force history. The public signature starts from rest. Bearing coefficients
  are frozen at that speed.
- [Experiment.run](https://github.com/tanakakao/robotorchan-twin/blob/76905011ec47fe708832f7bb887f8ed0674ca55d/src/robotorchan_twin/experiments.py#L60)
  takes a duration, optional force history, seed and scenario identifier.
  A scheduled fault can preserve mechanical state across internal boundaries
  within one experiment. This does not expose a caller-controlled continuation
  point. Inspection found no public export with a step method.
- [measure](https://github.com/tanakakao/robotorchan-twin/blob/76905011ec47fe708832f7bb887f8ed0674ca55d/src/robotorchan_twin/sensors.py)
  offers seeded nodal measurements and resampling of complete responses.
  Offline filtering cannot be assumed causal. A controller needs an explicit
  time at which a measurement becomes available.

## Reproduction

Run in a separate environment with the audited Git revision installed.
The following probe compares a continuous forced trajectory against a restart
at sample 250 with identical subsequent force samples.

```python
import numpy as np
import robotorchan_twin as rt

rotor = rt.create_equipment()
t = np.arange(501) / 5000
f = rt.harmonic_force(rotor, t, node=2, direction="x", frequency_hz=30.0, amplitude_n=1.0)
whole = rt.time_response(rotor, 1800.0, t, f)
restart = rt.time_response(rotor, 1800.0, t[:251], f[250:])
print(np.linalg.norm(whole.displacement[250]), np.linalg.norm(restart.displacement[0]))
print(np.max(np.abs(whole.displacement[250:] - restart.displacement)))
```

Boundary norms were 4.767872e−6 and zero. The maximum absolute component
difference was 2.050929e−6. These are diagnostics on generalized coordinates,
which include rotations and translations. They are not a vibration amplitude
in a single physical unit.

## Decision

Use the local voltage-driven motor for closed-loop research. It meets the
state, clock, fault and sensor requirements independently. No upstream change
or ROSS dependency is needed for this scope. Keep rotor studies offline.
A future rotor adapter would need a public continuation API, explicit drive,
shaft phase and speed evolution, causal sensors, and a split-versus-continuous
test with identical controls. Such a change belongs in a separate upstream PR.
