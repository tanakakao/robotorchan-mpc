# Phase 12 · Monitoring and fallback in simulation

## Diagnostic evidence

Install the optional [pinned anomaly package](../requirements-anomaly.txt) from
the repository root. The motor example also needs the qp extra.

```sh
python -m pip install -e ".[qp]" -r requirements-anomaly.txt
```

On a held-out reference of $n$ normal scores, the upstream
`robotorchan_anomaly.RankCalibrator` gives the conservative upper-tail rank

$$
p(s)=\frac{1+\#\{i:s_i\ge s\}}{n+1}.
$$

Larger scores indicate greater disagreement. Ties count toward the numerator.
With support and sufficient calibration, $p\le\alpha$ produces an alert.
The minimum possible p-value is $1/(n+1)$. A smaller threshold leads to
abstention. A p-value measures rarity relative to the reference. It gives no
probability of equipment failure. Pointwise statistical validity needs
exchangeable normal scores from the same procedure. Temporal dependence and
event grouping preclude interpreting alpha as an event rate.

## Stream and policy API

Import `Monitor` and `select_action` from `robotorchan_mpc.monitoring`.

- `Monitor(reference, *, alpha, score_id, profile_id, window=3, required=2, clear_after=3)`
  takes a finite, nonempty NumPy float64 vector and identifiers for the scoring
  procedure and reference population. Use a new instance for each stream and
  serialize updates. Keep reference and score definitions fixed.
- `monitor.step(timestamp, *, acquired_at, score, support) -> Signal` consumes
  one decision tick in strictly increasing seconds. Supply only available
  readings. Use None for a missing score and for an absent acquisition time.
  Any supplied score needs an acquisition timestamp. Future times, nonfinite
  scores and duplicate decisions are invalid. A delayed reading abstains,
  even when its value would look normal. Use the same clock for acquisition
  and decision ticks. Only exact timestamp equality counts as fresh.
- Support is `in_support`, `out_of_support` or `unknown`. Both unsupported
  and unknown conditions abstain. The signal preserves decision, support,
  reason, both timestamps, score identifiers, p-value when fresh, active event
  and opening or closing transition. An abstention can carry a diagnostic
  p-value. Never authorize control from that value alone.
- The upstream `EventTracker` opens on two alerts in three ticks by default.
  Three consecutive normal decisions close an active event. Abstention occupies
  a window position and interrupts recovery. An isolated alert suppresses
  nominal control immediately, even before the event opens.
- `select_action(problem, plan, signal, *, fallback_inputs=None, fallback_id=None)`
  expects a plan for this exact problem object and a signal at `problem.t0`.
  Pass the signal from the correct stream. The caller owns stream identity and
  state validity. The function returns a `Selection` with mode, read-only first
  action or None, reason, source and optional fallback validation result.

| Evidence and proposal | Selection |
|---|---|
| Supported normal, no open event, accepted plan | Nominal action with model version |
| Other cases with a named and verified alternative | Fallback action with application policy ID |
| Other cases without a verified alternative | Blocked, no action |

Supply both the policy identifier and its entire (N, nu) float64 sequence.
The selector rolls out the alternative from the current estimate using the
problem's model and disturbance forecast. `PlanResult` checks dynamics, finite
cost, state, input, terminal and rate limits including the first change from the
actual previous input. Tube margins and soft penalties still apply. The
feasibility tolerance is the smaller of the plan tolerance and 1e−6.
A malformed or infeasible alternative blocks the proposal. The fallback check
uses UNKNOWN solver status because no optimizer certified this sequence.
Its own `action` stays None. Only the separate selection exposes the checked
first move. No hold, zero input or restart is implicit.

## Motor replay

Run the [notebook](../examples/phase12.ipynb) or call
`robotorchan_mpc.monitoring_example.replay(enable_fallback=True)`.
The normalized motor obeys $x_{k+1}=0.8x_k+0.2u_k$ every second, with
$x_0=0.2$, previous drive zero, speed and drive in [0, 1] and maximum change
0.25. The four-step controller tracks 0.75 with Q=P=1, R=0.02 and a two-second
solve deadline. Its primary state measurement remains accurate. A redundant
speed channel supplies scripted absolute errors. Labels are evaluation metadata.
The illustrative normal reference has 19 evenly spaced values from 0 to 0.09
and alpha 0.05. It does not establish population false-positive rates.

The application proposes $u_{k+j}=\max(0,u_{k-1}-0.2(j+1))$ for four moves.
A false positive at 1 s costs one ramp step. Disabling the fallback stops
the replay there. With the ramp, bias at 4 and 5 s opens an event at 5 s.
Missing, late and unsupported readings at 7–9 s interrupt recovery.
The event closes at 12 s. Of 13 optimal nominal proposals, four are selected
and nine replaced. The [tests](../tests/test_monitoring.py) independently
propagate applied actions, check limits and exercise blocked alternatives,
timeouts and stale data.

The selector assumes trustworthy state estimates, model and constraints.
Loss of the primary sensor, actuator faults, physical safety certification
and enforcement of a combined monitoring and fallback deadline are outside
this simulation. A blocked proposal supplies no actuation instruction.
