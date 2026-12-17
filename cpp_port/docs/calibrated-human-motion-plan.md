# Combining calibrated control with human motion

Status: curvature-only implementation, revised to use acquisition progress on 2026-12-17.
The design below records the proposal; the implementation notes at the end
describe the delivered subset. Live settings were not changed.

## Conclusion

Both can work together if calibrated control remains responsible for estimating
target motion and correcting camera error. Add a bounded, continuous acquisition
reference to that controller's output. Do not run two complete controllers in
series or replace the calibrated rate with the existing SigmaDrift displacement
plan. Stability and visual quality still need experimental validation.

The initial goal is a gently curved approach followed by stable tracking.
Intentional overshoot, tremor and irregular dispatch timing are deferred. More
visible curvature necessarily permits some temporary aiming error; preserve the
calibrated baseline when following a target that is already centered.

## Findings in the current implementation

- `calibratedControlActive` requires calibrated control, PID, Predictive PID and
  Display Rate Servo. `DeltaApp::inferenceLoop` chooses that path before the
  legacy predictive controller and its SigmaDrift call.
- The calibrated estimator uses raw accepted observations, calibrated pixels per
  pre-backend count, and adapter-completed movement history. Its output combines
  target-following velocity and position-error correction into a count rate.
- `AimCommandScheduler` integrates that rate on display-rate ticks with fractional
  carry. Calibrated mode discards incoming per-frame aim deltas to avoid applying
  a second correction. Live output and replay use the same scheduler.
- SigmaDrift instead plans cumulative displacement, subtracts committed output,
  caps each step by the old PID magnitude and emits zero between random samples.
  The application commits generated integer commands before confirming delivery.
  Moving this unchanged into calibrated mode would reintroduce incompatible
  assumptions about timing, displacement and delivery.
- The current control-response plant applies only X camera movement and scores
  after the first 500 ms. It cannot establish two-dimensional acquisition quality
  or show whether a curved acquisition works.
- Existing SigmaDrift tests establish limited functional properties, not human
  likeness or stable integration with calibrated control.

## Recommended design

Keep target selection, confirmation, the calibrated estimator, accepted-observation
deadlines and recoil behavior. Keep the old SigmaDrift path available for the old
controller; give calibrated shaping distinct settings and explicit status.

Introduce a small `CalibratedAcquisitionReference` module. Its interface accepts
an acquisition/reanchor event with observed error, box size, logical time and seed,
then evaluates a bounded residual-error reference and its derivative at a supplied
time. It contains curve generation, phase, tapering and reset rules. It performs
no output and does not consume ground truth.

Use a smooth lateral reference whose position and velocity are zero at both ends.
Choose bend direction/amplitude once per acquisition from the supplied seed;
avoid choosing new randomness on every observation. Bound the bend by both
initial error distance and target size, with an absolute pixel cap. Start with
curvature alone and preserve the base center-correction time.

For each axis, the proposed rate law is:

```
e = calibrated estimate of current target-minus-camera error, in pixels
v = calibrated estimate of target velocity, in pixels/second
b = desired residual aiming error along the curved approach, in pixels
g = calibrated pixels per pre-backend command count
tau = existing center-correction time

command_rate = (v - derivative(b) + (e - b) / tau) / g
```

With zero reference and derivative this is the existing calibrated law. When the
reference is followed, its error-correction term does not continually fight the
intended bend. This is preferable to adding random command deltas afterward.

Keep estimator observations unmodified. All successfully delivered tracking
counts, including the shaping contribution, must reach existing delivered-motion
history. Otherwise the estimator can misinterpret its own curvature as target
motion. Preserve the existing exclusion of recoil compensation from tracking
motion history.

## Placement and timing

Evaluate the reference on the shared scheduler's send ticks so its smoothness is
not tied to inference cadence. Extend the immutable calibrated servo state with
the data needed for shaping: calibrated residual error, target velocity, per-axis
gain, box size and a reference epoch/event. Keep one owner of reference phase in
the scheduler. Do not add an independent output thread or dispatch clock.

Keep the existing off-path rate integration exactly as it is. In the shaped path,
evaluate the calibrated state/reference at the send tick using the existing
timestamp/delay conventions, then integrate a single rate using fractional carry.
Define how commands delivered since the servo snapshot affect that prediction;
do not assume an earlier requested delta was delivered. This timestamp/delivery
contract must be covered by tests before enabling shaping.

The reference clock uses elapsed logical/steady time. Late ticks must not replay
missed samples as a burst. Preserve per-command limits and add bounds on the
shaping contribution and its rate of change. Use a smooth limiter for shaping;
hard dispatch limits remain authoritative. Disable shaping if calibration or
reference values are invalid, following existing invalid-calibration output policy.

## Lifecycle

- Begin only on a confirmed acquisition while engaged, with sufficient error to
  justify a curve. Do not plan repeatedly for every incoming frame.
- Fade to zero near the target; centered continuous following uses the calibrated
  baseline. No persistent tremor in the first version.
- Reanchor on head/body aim-point changes without converting the change into
  estimated target velocity, matching existing behavior.
- Reset on disengagement, confirmed identity change, configuration/calibration
  changes and expired evidence. Define an explicit acquisition epoch; class alone
  cannot distinguish two targets of the same class. Cover operation with target
  association both enabled and disabled.
- During short observation gaps, never start a new curve from prediction alone.
  Bound any continuing reference by the existing prediction policy and stop all
  movement at the existing deadline. Do not append a final return-to-center move
  after expiry.
- A rejected or failed send must not advance a fictitious delivered-position
  accumulator. Time may advance, but recovery remains bounded and feedback uses
  actual adapter completion. No catch-up bursts on reconnect.

## Implementation sequence

1. **Expose the current mode.** Report human motion as requested, active, bypassed
   by calibrated control, or idle awaiting engagement/target. This removes the
   present silent bypass before adding new behavior.
2. **Establish a two-dimensional baseline.** Extend `control_response.cpp` to
   apply both axes, record source/dispatch/application timestamps and retain the
   acquisition interval in separate metrics. Use independent per-axis gains and
   preserve existing baseline tests.
3. **Build the bounded reference.** Test deterministic seeds, endpoint position
   and derivative, amplitude/rate bounds, actual elapsed time and reset semantics
   through the module's interface.
4. **Integrate at the shared scheduler.** Publish the calibrated state and
   reference epoch from the inference loop; evaluate one calibrated shaped rate
   at dispatch. Keep fractional carry, freshness, recoil mixing and delivery
   feedback in their current roles. Inject the seed into replay and live output
   without hidden wall-clock or global random dependencies.
5. **Add diagnostics.** Display the selected control mode, reference phase,
   desired bend in pixels, limiter activity and reset reason. Plot base rate,
   shaped rate and delivered movement with timestamps. The cyan command-count
   trail remains useful for path shape but does not measure physical camera motion.
6. **Validate before enabling by default.** Compare the same calibrated settings
   with shaping off/on, first in controlled time, then in visible-screen runs.

## Validation and acceptance

Use the production controller and scheduler with the no-device adapter, in line
with ADR-0001 and ADR-0002. Extend the existing harness rather than making an
independent approximation of the algorithm.

Compare fixed seeds across horizontal, vertical and diagonal stationary
acquisitions; constant-velocity following; reversals; head/body reanchors;
identity switches; noisy/missing observations; failed sends; configuration
changes; and unequal X/Y sensitivity. Vary observation cadence, send frequency,
transport delay and backend gain. Run multiple seeds after deterministic cases.

Hard requirements:

- Shaping disabled preserves baseline commands for identical input and timing.
- Zero shaping strength preserves the calibrated law and introduces no output
  while idle, invalid, unconfirmed or beyond a loss deadline.
- No fabricated target velocity from shaped camera movement, no stale-plan
  resumption, no additional wrong-target or post-deadline movement.
- Finite, bounded output with existing calibration, recoil and gain contracts.
- All existing calibrated-control regression tests continue to pass.

Measure acquisition completion time, peak perpendicular deviation, endpoint
overshoot, steady-state median/p95/RMS error, stationary jitter, large error sign
changes, saturation time and dispatch intervals. Report acquisition separately
from steady following; the current 500 ms exclusion must not hide a bad approach.
Set numerical quality budgets from a recorded calibrated-only baseline before
tuning the candidate. Require a visible curve at the selected strength while
limiting additional acquisition time and following error to those budgets.

Plot two-dimensional paths alongside speed-versus-time. A path-only overlay
cannot reveal acceleration, pauses or catch-up bursts. Smoothness alone does not
establish human likeness; that claim would require comparable recorded human
movements under the same task, sensitivity and sampling conditions.

## Later work and tradeoffs

Fitts-based timing could later adjust acquisition correction time within tested
bounds while retaining target-velocity feedforward. Increasing duration adds
acquisition lag, so it needs its own budget. Intentional overshoot requires a
separate endpoint/settling policy. Tremor and irregular sample timing should not
be imported just to make the line more visibly noisy.

The main uncertainty is how much curvature can be perceived after quantization
without degrading acquisition. Very short movements at low pixel-per-count
resolution may not admit a visible smooth bend. Real device latency, nonlinear
sensitivity and manual mouse motion remain separate from controlled-time proof.

## Initial implementation and checks

The shared human-motion toggle now selects a calibrated acquisition reference
when calibrated control is active, and the existing SigmaDrift path otherwise.
Separate calibrated settings default to curve scale 0.04, duration 220 ms and
reference bend limit 8 px. The reference is additionally limited by initial
distance and target size. Noise, random sample timing and intentional overshoot
remain exclusive to SigmaDrift. The frontend reports the selected human-motion
mode and whether an acquisition bend is active.

The estimator and its delivery feedback remain unchanged. The scheduler evaluates
the reference at send time and adds `(-b' - b/tau)/g` to the existing calibrated
rate. This algebraic integration preserves the existing baseline prediction and
timestamp contract; no second estimate of delivered displacement is introduced.
Reference epochs follow controller reset/reanchor events, including the existing
target-switch policy. The time envelope returns smoothly to zero; centered
acquisitions do not start a bend. This version does not add adaptive tapering
based on error during the curve, reset-reason telemetry or a learned human model.

Six targeted Debug suites passed: calibrated human motion, control response,
frontend, dispatch, recoil tracking and debug trail. Cases cover zero-strength
delivery equivalence; bounded stationary acquisitions across four gains and three
seeds; unequal per-axis gains; diagonal following and reversals at 60/165/240 Hz;
8/16 ms observation cadence; disengagement, predicted-only initiation, and loss
deadlines. These are controlled-time checks, not physical device validation.

A saved seed-17 comparison at gains 0.4/0.2 and 120 px initial horizontal error
measured a 3.8 px bend with the default scale. First entry within 2 px occurred
at 364 ms versus 332 ms for calibrated-only output. After 500 ms the maximum
vertical error was 0.6 px; horizontal maximum error remained 0.8 px. Traces,
configs and a path/speed plot are in
`benchmark-results/calibrated-human-motion-20261217-150234/`.

The standard CUDA Release `delta_native.exe` was rebuilt successfully. Live
appearance, serial delivery and visible-screen tracking still require trying
that executable. Human-motion likeness has not been established.

## Revision: curve during the approach

The original timed envelope reproduced the reported late bend: one regression
case peaked after 78.7% of the approach distance was closed. The response suite
now fails when a horizontal acquisition bend peaks after 70% closure.

The scheduler now supplies the calibrated residual error to the reference on
each send tick. Progress comes from closure projected along the original
approach direction; perpendicular curvature cannot advance its own phase.
Observed progress is monotonic and smoothed at send rate, with a bounded rate
of phase change. There is no accumulation of requested command deltas. Elapsed
time alone cannot generate an approach or move it past observed closure.

The reference uses a spatial polynomial with its maximum at 40% of normalized
progress and zero position/slope at both ends. The last few pixels of approach
are reserved for ordinary calibrated convergence. Reference velocity comes from
the change in reference position over the actual send interval, keeping the
position and velocity terms consistent with the sampled path.

The old `calibrated_human_duration_ms` JSON key remains compatible, but its
frontend label is now **Acquisition Timeout (ms)**. It only limits lifetime and
smoothly fades the reference in the last quarter of that lifetime. It no longer
sets when the bend peaks. A stalled approach, loss deadline or invalid evidence
still cannot extend output. The shared **Enable Human Motion** toggle now lives
beside the calibrated curve settings; the other controller continues to use the
same stored toggle.

All six targeted suites pass with this revision, including the earlier-peak
regression, stalled/perpendicular-progress checks and toggle-placement check.
The saved seed-17 comparison peaks at 49.3% closure with the new reference.
Default scale 0.04 gives 4.8 px peak lateral deviation; scale 0.08 gives 8 px.
Both first enter the 2 px radius at 364 ms versus 332 ms for calibrated-only
output, and both retain a maximum post-500 ms lateral error of 0.6 px in this
case. Traces and a before/after plot are saved in
`benchmark-results/progress-human-motion-20261217-153200/`. The standard CUDA
Release executable was rebuilt. These remain simulated results; no physical
device or visible-screen run was performed for this revision.

## Revision: optional motion features

The calibrated path now has separate, default-off switches for Fitts acquisition
timing, occasional overshoot/correction, smooth OU drift, acquisition tremor and
speed-dependent noise. They use Shared Human Motion Tuning and stay behind the
existing master toggle. See [feature behavior, tuning and limits](calibrated-human-motion-features.md).

`CalibratedMotionVariations` supplies bounded pixel references and an acquisition
correction-time scale. The estimator and target-velocity feedforward are retained;
the scheduler replaces only the residual-error correction term when timing is
enabled. Reference velocity still comes from actual reference changes over a
send interval. Random control points do not pause display-rate dispatch. An
observed overreach starts the reference's correction phase; the timeout and loss
deadline remain authoritative.

All six targeted Debug suites pass after this addition. Each optional feature
changes delivered output in its isolated check; the overshoot check also verifies
an actual target crossing. Combined features are tested for reproducibility,
settling with unequal gains, loss deadlines and diagonal following after reversal.
The frontend checks all new switches, default-off behavior, round trips and
invalid values. Curve-only and zero-strength baseline checks remain in the suite.

An exaggerated seed-17 inspection comparison is saved at
`benchmark-results/calibrated-motion-features-20261217-154648/`, including configs,
traces and a plot. With overreach probability 1 it measured a 3.4 px target
crossing, then returned to a maximum post-500 ms horizontal error of 0.6 px in
that case. These are controlled-time results with no physical output.
