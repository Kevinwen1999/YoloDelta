# Optional calibrated acquisition features

Keep Predictive PID, PID, Display Rate Servo, Calibrated Control and **Enable
Human Motion** enabled. The saved preset prepares all additional switches in
**Calibrated Human Motion**, while the master **Enable Human Motion** defaults
off. For isolated comparisons, turn the additional switches off and enable them
individually. Their values live in **Shared Human Motion Tuning**.

| Calibrated switch | Shared tuning | Behavior |
| --- | --- | --- |
| Fitts Acquisition Timing | Fitts A/B, target width | Distance and target size determine acquisition correction time. Very small A/B values keep normal speed; larger requests can slow correction up to 2x. Target-following velocity is unchanged. |
| Occasional Overshoot + Correction | Overshoot Probability | Selects overreach per acquisition. A confirmed crossing starts a smooth 100 ms return of the reference; calibrated feedback then finishes convergence. |
| Smooth OU Drift | OU Drift Sigma | A mean-reverting random reference, smoothed over 40 ms rather than added as raw command jitter. |
| Acquisition Tremor | Tremor Max | A seeded 8–12 Hz reference with a bounded amplitude, faded out at the acquisition endpoints. |
| Speed-dependent Noise | Signal Noise | Speed-related variation in the reference, smoothed over 20 ms and faded out at the endpoints. |

**Mean Sample Interval** controls randomly spaced drift/noise updates, clamped to
2–25 ms. Those updates are interpolated/smoothed while output continues at the
configured display rate. They do not hold or repeat relative movement commands.
Tremor uses its own continuous sinusoidal phase, not this sample interval.

Calibrated curvature still uses **Acquisition Curve Scale** and **Maximum Bend**.
The separately labeled SigmaDrift curvature setting applies when calibrated
control is off. Fallback Target Width is used only when a valid box width is
unavailable; changing it does not override a valid detected box.

## Bounds and feedback

All effects are acquisition-only. They fade or stop at the acquisition timeout,
disengagement, invalid evidence or the existing loss deadline. They do not create
continuous idle tremor. Successfully delivered tracking movement, including the
variations, reaches the existing calibrated motion history. Recoil compensation
keeps its existing separate treatment. Requested commands are not treated as
physical delivery.

Fitts timing modifies only the residual-error correction. Its movement-time
request is `A + B * log2(1 + distance / width)` milliseconds; one quarter of that
request is interpreted as the correction time, limited between the original
calibrated correction time and twice that time. The effect blends back to the
original response as acquisition completes. It cannot accelerate the baseline.

Overreach is limited by 2–8% of initial distance, 15% of target width, and an
absolute 6 px ceiling. It begins returning after observations show at least 60%
of that selected overreach. A timeout may end an attempt before it crosses; the
deadline is never extended to finish a correction.

Combined drift/noise/tremor is limited per axis to the smaller of 2 px and 5% of
target width, before endpoint fading. OU sigma is bounded to 5, tremor amplitude
to 1 px, and signal-noise coefficient to 2 on the calibrated path. These are
internal bounds; the old SigmaDrift implementation retains its own semantics.
Subpixel effects can be visually subtle after output-count quantization.

## Suggested first comparison

Keep the curve scale at 0.04–0.08. Try one additional switch at a time:

- Timing: A = 50 ms, B = 180 ms. Larger distant/small-target acquisitions show
  more effect than close or wide targets.
- Overreach: probability = 0.1, acquisition timeout = 400 ms. Temporarily use
  probability = 1 when inspecting whether a correction occurs, then reduce it.
- Drift: sigma = 0.5, mean sample interval = 8 ms.
- Tremor: maximum = 0.2 px.
- Noise: coefficient = 0.03, mean sample interval = 8 ms.

Save the same sensitivity and scene when comparing settings. Timing and
intentional overshoot trade acquisition speed/error for variation. Smooth output
alone does not establish human likeness.

## Saved startup preset

Captured from the live application on 2026-12-17. The master switch is deliberately
off at startup; enabling it uses these saved values and prepared feature switches.
Changing startup defaults does not alter an already-running session.

| Setting | Saved value |
| --- | --- |
| Enable Human Motion | false |
| Acquisition Curve Scale | 0.15 |
| Acquisition Timeout | 400 ms |
| Maximum Bend | 12 px |
| Fitts / Overshoot / Drift / Tremor / Noise switches | all true |
| Fitts A / B | 0.1 / 0.15 ms |
| Fallback Target Width | 10 px |
| Overshoot Probability | 0.15 |
| SigmaDrift Curvature | 0.012 |
| OU Drift Sigma | 0.5 |
| Tremor Max | 0.15 px |
| Signal Noise | 0.02 |
| Mean Sample Interval | 8 ms |

## Validation scope

The automated checks use the production calibrated estimator, shared scheduler
and a two-dimensional simulated camera, with no physical output. They verify
each feature changes delivered movement, overreach crosses before correcting,
effects settle without persistent jitter, seeds reproduce output, sample timing
changes variations, and combined features preserve loss deadlines and recover
following after reversals. Frontend checks cover defaults, control placement,
round trips and invalid toggle values. Physical device delivery and visible-screen
appearance still need comparison in the application.
