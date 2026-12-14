# Recoil while tracking

Calibrated tracking applies recoil once, in output counts, after generating the
tracking command. Legacy rate integration and advanced profile deltas retain
their standalone amounts. Controller response time and sensitivity calibration
do not multiply the recoil contribution. A centered target still gets recoil
output even when its tracking command is zero.

Delivery feedback identifies the recoil portion separately. Target velocity and
camera-motion prediction use the tracking portion: compensation that cancels
external recoil is not evidence of target movement. This also handles opposite
tracking/recoil commands that sum to zero and output clipping. Failed output
does not enter delivered-motion history.

Older, non-calibrated controller paths retain the virtual aim-offset approach.
Their accumulated offset now belongs to the firing scheduler, so target resets
cannot restart a hold. The physical cancellation tests below cover calibrated
tracking, the mode reported in live testing.

| Setting | Behavior |
| --- | --- |
| Direct Legacy Recoil Output | Enables legacy recoil. Calibrated tracking combines its unchanged rate with tracking output. |
| Virtual Recoil Aim Offset | Retains the legacy tracking-only option. Calibrated mode applies it at output rather than amplifying an aim offset. |
| Advanced profile + F7 | Uses the same scheduled pattern deltas with or without calibrated tracking. |
| F7 fallback / mode and engage checks | Existing standalone legacy gates are unchanged. |

Merely detecting a target while engagement is off must not suppress standalone
profile output. Calibrated tracking does not consume the profile delta stream.
The firing scheduler owns accumulated recoil, independently of target identity.
Target switches, dampening, detection loss and late acquisition preserve its
current position. Tracking reads that position without consuming the standalone
delta stream twice. Release, disabling the recoil source, mode change and a new
advanced profile sequence reset recoil; resetting a target controller does not.

## Regression coverage

`delta_recoil_tracking_tests` executes the production inference loop with
controlled time and synthetic detections. The original reproduction held fire
against a centered target with calibrated control and virtual recoil enabled;
the calibrated Y output remained zero because that controller bypassed the
adjusted aim point.

An initial fix still tied the accumulator to the target controller. A follow-up
reproduction switched targets 50 ms into a hold: expected legacy offset 30,
actual offset 10. The profile could similarly lose its completed pattern, while
acquisition partway through a hold omitted recoil before acquisition. Moving
the accumulator into `RecoilScheduler` fixes this lifetime mismatch.

A second reproduction simulated the opposing camera recoil that standalone
compensation cancels. The offset-based calibrated path produced 21 px of drift
after 600 ms instead of zero. The corrected output/feedback separation passes
with both recoil modes, target replacement and a detection gap, at gains
0.4/1/2 px per count and response times 20/80/200 ms. Maximum error across those
18 cases is 2.4 px, bounded by integer output and observation timing.

Coverage includes legacy and advanced recoil with calibrated and older tracking,
profile final-position hold, release and sequence reset, ownership gates, and
scheduled movement fed back into a simulated camera while the target moves.
Existing recoil scheduler, dispatch, and control-response suites check standalone
behavior and tracking stability. Handoff coverage includes both controller
families, both recoil sources, late acquisition, detection dampening and loss.

Run after building the corresponding Release targets:

```powershell
ctest --test-dir cpp_port/build/vs2022-cuda-probe -C Release `
  -R 'delta_(recoil.*|dispatch|control_response|benchmark)_tests' --output-on-failure
```

These checks do not validate a particular game's recoil model, GPU detector
quality, physical mouse delivery, or sensitivity calibration.

## Visible-screen simulation

The GPU harness accepts `--hold-fire` (`-HoldFire`), `--recoil-profiles PATH`
(`-RecoilProfiles`), `--recoil-disturbance` (`-RecoilDisturbance`) and
`--tracking-off` (`-TrackingOff`). The disturbance follows the configured rate or
profile independently of delivered output. Tracking-off suppresses observations
to test standalone compensation while retaining real capture/inference. The `handoff` scenario
replaces target identity 1 with identity 2 at 600 ms; `dropout` injects a detection
gap. These runs use real DXGI capture and GPU inference with simulated camera
output, and never open a mouse or serial output adapter. Recoil output is advanced
at independent dispatch ticks using production rate/profile and output-mixing
code. This does not test physical output delivery or the live worker threads.

Five visible-screen runs on the RTX 3070 with the train4 model passed capture
validity checks. All three tracking runs performed one identity handoff. Late
vertical view variation (after 1200 ms) and median shift from the no-recoil
tracking baseline were:

| Run | View variation | Median shift from tracking baseline |
| --- | ---: | ---: |
| Tracking without recoil | 1.59 px | 0 px |
| Legacy recoil with handoff | 1.52 px | -0.14 px |
| Advanced ramp with handoff | 1.59 px | approximately 0 px |
| Standalone legacy compensation | 0.24 px | not applicable |
| Standalone advanced compensation | 0 px | not applicable |

The advanced handoff still required several confirmation frames: it recorded
eight movements attributed to the previous identity around replacement, versus
four in the no-recoil baseline. These exploratory runs establish compensation
continuity and absence of sustained amplification, not perfect target selection.

Local evidence, configurations, captured frames and interactive reports are in
[`recoil-cancellation-20261021`](../benchmark-results/recoil-cancellation-20261021/summary.json).
The current CUDA application is `build/vs2022-cuda-probe/Release/delta_native.exe`.
