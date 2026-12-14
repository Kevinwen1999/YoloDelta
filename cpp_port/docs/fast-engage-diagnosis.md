# Far-target engage wobble

The production calibrated controller can reproduce repeated overshoot against
one stationary target with perfect detections and recoil off when its assumed
camera response differs from the simulated response. This establishes a tuning
and timing mechanism for the reported symptom. It does not establish the cause
on the physical device: its actual pixels/count and completion-to-visible-motion
delay have not been measured in this investigation.

## Reproduction before changing the controller

Use `DeltaApp::replay`, the real calibrated controller, aim scheduler, output
transform and delivery feedback. Start 400 px from a fixed target, with 16 ms
observations, 12 ms observation age, 165 Hz output, and no acquisition gates.
The simulated camera responds to dispatched output, so counter-steering changes
subsequent detections. Target motion, detection noise, target switching and recoil
are absent from the minimal reproduction.

Build the benchmark once:

```powershell
cmake --build cpp_port/build/vs2022-x64 --config Release --target delta_control_response
```

The following command creates a fresh evidence directory and exits 1 on the
reproduced wobble. Omitting `-Output` generates a unique directory automatically.

```powershell
./cpp_port/benchmarks/run-fast-engage.ps1 -TransportDelayMs 24 -AssertStable
```

Observed twice with identical results: 13 px overshoot, eight crossings outside
the ±2 px band, first arrival near center at 129 ms, then settling at 904 ms.
First arrival near center alone would therefore be a misleading success metric.
The diagnostic gate allows 12 px overshoot and two crossings; those are explicit
investigation thresholds, not a universal acceptance criterion for every target
size. Passing that gate does not establish convergence within the time window;
settling is reported separately.

Change only the modeled delay to match the same simulated 24 ms response:

```powershell
./cpp_port/benchmarks/run-fast-engage.ps1 -TransportDelayMs 24 -ResponseDelayMs 24 -AssertStable
```

This exits 0: zero overshoot, zero crossings and 456 ms settling. Here 24 ms is
an injected test condition, not a recommended value for the user's device.

The old control-response summary starts at simulation time 500 ms. It misses
much of initial acquisition. `measure-engage.ps1` combines observations and
applied movement events from the first available observation onward, reporting
overshoot, hysteretic crossings, first arrival and settling separately.

## One-variable comparisons

Unless specified otherwise, these runs use 1 actual/configured px per count,
80 ms response time, modeled delay 0 ms and velocity alpha 0.23. Errors and
settling cover the first second after the first available observation.

| Change | Overshoot | Crossings outside ±2 px | Settling |
| --- | ---: | ---: | ---: |
| Actual output delay 1 ms | 0 px | 0 | 367 ms |
| Actual output delay 24 ms | 13 px | 8 | 904 ms |
| Same 24 ms delay, modeled correctly | 0 px | 0 | 456 ms |
| Unmodeled 24 ms delay, response time 40 ms | 186 px | 10 | beyond window |
| Unmodeled 24 ms delay, response time 160 ms | 0 px | 0 | 832 ms |
| Unmodeled 24 ms delay, velocity alpha 0.1 | 6 px | 2 | 408 ms |
| Unmodeled 24 ms delay, velocity alpha 0.5 | 59 px | 11 | beyond window |
| Actual gain 0.4, configured gain 1; actual delay 1 ms | 55.2 px | 2 | 929 ms |
| Same actual gain 0.4, configured correctly | 0 px | 0 | 401 ms |

Faster response is not intrinsically broken: with the 1 ms plant delay, a 40 ms
response gives zero overshoot and 161 ms settling. Its combination with unmodeled
delay is the problematic case. Overestimating delay also has a cost: modeling
36 ms for a 24 ms plant did not settle within the first second.

![Acquisition overview and near-center detail](../benchmark-results/fast-engage-20261021/acquisition.png)

The full 19-case sweep, live configuration snapshot, run inputs, executable
hashes and per-event traces are in
[`fast-engage-20261021`](../benchmark-results/fast-engage-20261021/sweep-summary.json).
These local evidence files are ignored by Git. Regenerate the plot with:

```powershell
python cpp_port/benchmarks/plot_fast_engage.py cpp_port/benchmark-results/fast-engage-20261021
```

## Parameters relevant to the running app

The read-only `/api/pid` snapshot showed predictive PID with calibrated control,
PID and display-rate servo enabled; calibration 1 px/count on both axes, response
80 ms, modeled response delay 0 ms, velocity alpha 0.23 and hybrid aim selection.
These conditions select the calibrated controller. The snapshot is not a
measurement of the actual camera response.

| Parameter | Effect and diagnostic use |
| --- | --- |
| `calibrated_pixels_per_count_x/y` | Correct conversion between output counts and visible camera movement, including the backend gain and application sensitivity. Measure both axes; a default value of 1 may or may not be correct. Zoom and sensitivity changes can invalidate a calibration. |
| `calibrated_response_delay_ms` | Aligns delivered output with when its camera effect becomes visible. Measure this delay. Observation age is already used separately; copying total capture/inference latency here can double-count it. |
| `calibrated_response_time_s` | Smaller values correct position more aggressively. After calibration, compare 0.08 with 0.12/0.16 for damping versus slower acquisition. Do not shorten this merely to make a far snap faster. |
| `predictive_pid_velocity_alpha` | Smooths the target velocity estimated after subtracting own camera movement. Incorrect gain/delay can turn camera response into apparent target velocity. A temporary comparison around 0.1 can distinguish that effect; lower values also delay following real target changes. Alpha 0 is an isolation experiment, not a general tracking recommendation. |
| `aim_mode`, head/body aim ratios | Hybrid can change the requested point as head/body observations change. Compare a single class during diagnosis. Alternating requested points is different from overshooting one fixed point. |
| Detection dampening, target guard and association | Can pause, reset or reanchor acquisition when detections become unstable. Record readiness, selected class/box and identity around each reversal before changing gates. |
| Servo frequency and `raw_max_step_x/y` | Affect command cadence, rounding and saturation during large corrections. A cap can stretch acquisition; a higher output rate does not remove delayed camera response. |

The classic `kp/ki/kd`, predictive PID gain/ramp/dead-zone/human-motion settings,
and classic PID settle settings do not supply the calibrated controller's
correction law. Adjusting those is not the first way to damp this active path.
Its position correction uses response time and pixels/count, with velocity
feed-forward. Prediction age/timeout limits are safety/freshness policy, not
substitutes for matching camera gain and response delay.

## Debugging the physical report

1. Freeze the live configuration and repeat a stationary far engage at several
   offsets, with recoil off and one aim class. Score the first second, including
   sign changes after first arrival, rather than only late steady-state error.
2. Measure output-count-to-camera displacement separately for X and Y at the
   actual sensitivity/backend, then completion-to-visible-response delay. A serial
   write completion or UI latency estimate alone does not measure camera motion.
3. Re-run with those measured values. Change only response time next; compare
   velocity alpha afterward. Keep all other settings fixed for each segment.
4. Restore hybrid selection, detector uncertainty, recoil and rapid re-engages
   separately. If reversals coincide with a different selected class or aim
   point, investigate selection. If they coincide with output-ready resets,
   investigate acquisition gates. If they occur on one uninterrupted fixed point,
   inspect delivered-motion timing and the controller rate.
5. A useful trace links observation time, selected box/class and requested point,
   output readiness, scheduled rate, dispatched counts, adapter completion and
   subsequent visible camera response. Frame-age and response-delay errors must
   be separated. If matched calibration still fails with perfect observations,
   that is a strong controller/scheduling bug candidate and the trace becomes
   the regression input.

No production controller changes or live parameter writes were made for this
investigation. The added scripts expose the engage transient and retain a
deterministic red/green diagnostic command. Physical-device causation remains
unconfirmed; the controlled-time plant uses a fixed linear camera gain and fixed
delay, and does not model acceleration, perspective-dependent gain or variable
device latency.
