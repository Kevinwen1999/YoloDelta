#include "delta/dispatch.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
auto at(int ms) { return delta::SteadyClock::time_point(std::chrono::milliseconds(10000 + ms)); }
}

int main() try {
    {
        delta::CalibratedMotionVariationConfig options;
        options.fitts = options.overshoot = options.drift = options.tremor = options.noise = true;
        options.fitts_a_ms = 100; options.fitts_b_ms = 180;
        options.overshoot_probability = 1;
        options.ou_sigma = 3; options.tremor_amplitude = .8; options.signal_noise = 1;
        delta::CalibratedAcquisitionReference first, repeated;
        first.begin(1, 17, at(0), 120, 0, 40, .04, 400, 8, options);
        repeated.begin(1, 17, at(0), 120, 0, 40, .04, 400, 8, options);
        bool slowing = false, forward_overshoot = false;
        for (int ms = 0; ms <= 500; ms += 5) {
            const double remaining = ms < 180 ? 120 * (1 - ms / 180.0) : ms < 250 ? -4 : 0;
            const auto a = first.sample(at(ms), remaining, 0);
            const auto b = repeated.sample(at(ms), remaining, 0);
            require(a.x == b.x && a.y == b.y && a.correction_scale == b.correction_scale,
                    "Optional motion must be deterministic for the same seed and observations");
            require(std::isfinite(a.rate_x) && std::isfinite(a.rate_y) &&
                    std::hypot(a.x, a.y) < 16 && a.correction_scale >= 1 && a.correction_scale <= 2,
                    "Optional motion must obey pixel and correction-time bounds");
            slowing = slowing || a.correction_scale > 1;
            forward_overshoot = forward_overshoot || a.x < -.5;
            if (ms >= 400) require(!a.active && a.correction_scale == 1,
                                   "Acquisition variations must expire and restore calibrated response");
        }
        require(slowing && forward_overshoot, "Timing and overreach must affect the acquisition reference");
    }
    {
        delta::CalibratedAcquisitionReference reference;
        reference.begin(1, 17, at(0), 100, 0, 40, .06, 220, 8);
        auto first = reference.sample(at(0), 100, 0);
        const auto stalled = reference.sample(at(100), 100, 20);
        require(stalled.progress == 0 && !stalled.active && stalled.rate_y == 0,
                "Elapsed time and perpendicular motion must not advance acquisition progress");
        auto early = reference.sample(at(110), 60, 0);
        require(early.progress > 0 && std::abs(early.y) > .1,
                "Observed distance closure must produce a bend during the approach");
        auto last = reference.sample(at(220), 60, 0);
        require(first.x == 0 && first.y == 0 && first.rate_y == 0 && !last.active,
                "Curve endpoints must preserve position and rate");
        reference.begin(2, 17, at(0), 100, 0, 40, .06, 220, 8);
        for (int ms = 0; ms < 500; ++ms) {
            auto s = reference.sample(at(ms), 100 - ms * .4, 0);
            require(std::hypot(s.x, s.y) <= 6.001 && std::hypot(s.rate_x, s.rate_y) < 400,
                    "Reference position and speed must remain bounded");
        }
        reference.begin(2, 17, at(500), 100, 0, 40, .06, 220, 8);
        require(!reference.sample(at(500), 60, 0).active, "Repeated epochs must not restart");
        reference.begin(3, 17, at(500), 1, 0, 40, .06, 220, 8);
        require(!reference.sample(at(550), 1, 0).active, "Centered targets must not acquire persistent tremor");
    }
    delta::RuntimeConfig runtime;
    runtime.calibrated_human_fitts_enable = runtime.calibrated_human_overshoot_enable = false;
    runtime.calibrated_human_drift_enable = runtime.calibrated_human_tremor_enable = runtime.calibrated_human_noise_enable = false;
    runtime.calibrated_human_duration_ms = 220;
    runtime.calibrated_human_max_offset_px = 8;
    runtime.predictive_pid_human_motion_enable = true;
    runtime.calibrated_human_curve_scale = .06F;
    delta::DisplayRateServoState servo;
    servo.valid = true;
    servo.velocity_x = 100;
    servo.calibrated_error_x = 100;
    servo.calibrated_target_width = 40;
    servo.calibrated_reference_epoch = 1;
    servo.calibrated_reference_fresh = true;
    servo.calibrated_reference_seed = 17;
    delta::AimCommandScheduler scheduler;
    bool lateral = false;
    for (int ms = 0; ms < 400; ms += 10) {
        servo.updated_at = servo.observation_time = at(ms);
        servo.calibrated_error_x = std::max(0.0F, 100 - ms * .6F);
        auto result = scheduler.step(at(ms), {}, {}, servo, runtime, 100, true, true);
        if (result.command && result.command->dy) lateral = true;
    }
    require(lateral, "Calibrated human motion must reach actual scheduled Y commands");
    for (int ms = 400; ms < 600; ms += 10) {
        servo.updated_at = servo.observation_time = at(ms);
        auto result = scheduler.step(at(ms), {}, {}, servo, runtime, 100, true, true);
        require(!result.command || result.command->dy == 0, "A completed curve must not restart on every frame");
    }
    servo.calibrated_error_x = 100;
    {
        auto off = runtime, zero = runtime;
        off.predictive_pid_human_motion_enable = false;
        zero.calibrated_human_curve_scale = 0;
        delta::AimCommandScheduler a, b;
        for (int ms = 0; ms < 500; ms += 7) {
            servo.updated_at = servo.observation_time = at(ms);
            servo.velocity_x = 137;
            auto x = a.step(at(ms), {}, {}, servo, off, 165, true, true);
            auto y = b.step(at(ms), {}, {}, servo, zero, 165, true, true);
            require(x.command.has_value() == y.command.has_value(), "Zero strength must preserve baseline dispatch");
            if (x.command) require(x.command->dx == y.command->dx && x.command->dy == y.command->dy,
                                   "Zero strength must preserve every baseline command");
        }
    }
    {
        delta::AimCommandScheduler s;
        servo.updated_at = servo.observation_time = at(0);
        servo.calibrated_reference_fresh = false;
        auto prediction = s.step(at(0), {}, {}, servo, runtime, 100, true, true);
        require(!prediction.human_reference.active, "Prediction alone must not start a curve");
        servo.calibrated_reference_fresh = true;
        servo.expires_at = at(40);
        for (int ms = 10; ms < 80; ms += 10) {
            servo.updated_at = at(ms);
            auto sample = s.step(at(ms), {}, {}, servo, runtime, 100, true, true);
            if (ms >= 40) require(!sample.command, "Curves must never extend the prediction deadline");
        }
        servo.expires_at = {};
        require(!s.step(at(80), {}, {}, servo, runtime, 100, true, false).command,
                "Disengagement must stop shaped output");
        servo.calibrated_reference_fresh = false;
        servo.updated_at = servo.observation_time = at(90);
        require(!s.step(at(90), {}, {}, servo, runtime, 100, true, true).human_reference.active,
                "Reengagement with prediction alone must not resume an old curve");
    }
    std::cout << "Calibrated human motion checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
