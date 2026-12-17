#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "delta/core.hpp"
#include "delta/calibrated_motion_variations.hpp"

namespace delta {

// Smooth residual-error reference in screen pixels. No requested/delivered
// displacement accumulator: the calibrated estimator owns camera feedback.
class CalibratedAcquisitionReference {
public:
    struct Sample {
        double x = 0, y = 0, rate_x = 0, rate_y = 0, progress = 1;
        bool active = false;
        double correction_scale = 1;
    };

    void reset() { epoch_ = 0; cancel(); }
    void cancel() { amplitude_ = 0; planned_ = false; }

    void begin(std::uint64_t epoch, std::uint64_t seed, SteadyClock::time_point now,
               double error_x, double error_y, double width, double scale,
               double duration_ms, double max_offset, CalibratedMotionVariationConfig variations = {}) {
        if (epoch == epoch_) return;
        epoch_ = epoch;
        cancel();
        if (!std::isfinite(error_x) || !std::isfinite(error_y) || !std::isfinite(width) ||
            !std::isfinite(scale) || !std::isfinite(duration_ms) || !std::isfinite(max_offset)) return;
        const double distance = std::hypot(error_x, error_y);
        width = width > 0 ? width : std::max(1.0, variations.fallback_width);
        if (distance < std::max(8.0, width * .5)) return;
        // Stable per-acquisition variation, independent of frame/send cadence.
        auto hash = seed + epoch * 0x9e3779b97f4a7c15ULL;
        hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
        hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
        hash ^= hash >> 31;
        const double variation = .7 + .3 * double((hash >> 1) & 65535) / 65535;
        amplitude_ = std::min({distance * std::clamp(scale, 0.0, .15), width * .25,
                               std::clamp(max_offset, 0.0, 12.0)}) * variation;
        if (hash & 1) amplitude_ = -amplitude_;
        normal_x_ = -error_y / distance;
        normal_y_ = error_x / distance;
        direction_x_ = error_x / distance;
        direction_y_ = error_y / distance;
        variations_.begin(hash, now, distance, width, direction_x_, direction_y_, variations);
        planned_ = true;
        distance_ = distance;
        finish_distance_ = std::min(distance * .25, std::max(2.0, width * .1));
        start_ = previous_tick_ = now;
        progress_ = goal_ = previous_x_ = previous_y_ = 0;
        duration_ = std::clamp(duration_ms, 120.0, 400.0) / 1000;
    }

    Sample sample(SteadyClock::time_point now, double error_x, double error_y) {
        Sample result;
        const double elapsed = std::chrono::duration<double>(now - start_).count();
        if (!planned_ || elapsed < 0 || now < previous_tick_) return result;
        if (elapsed >= duration_ || !std::isfinite(error_x) || !std::isfinite(error_y)) {
            cancel();return result;
        }
        // Project measured residual error along the original approach direction.
        // Lateral movement from this reference cannot advance its own phase.
        const double remaining = error_x * direction_x_ + error_y * direction_y_;
        if (remaining <= finish_distance_ && !variations_.holdingEndpoint()) {
            cancel();return result;
        }
        goal_ = std::max(goal_, std::clamp((distance_ - remaining) /
            (distance_ - finish_distance_), 0.0, 1.0));
        const double dt = std::chrono::duration<double>(now - previous_tick_).count();
        // Smooth observation steps at send rate. Progress never outruns observed
        // closure, and a failed send/stalled approach cannot advance it by time.
        const double step_dt = std::min(dt, .05);
        progress_ += std::min((goal_ - progress_) * (1 - std::exp(-step_dt / .008)), 12 * step_dt);
        const double u = progress_, r = 1 - u;
        constexpr double normalization = .4 * .4 * .6 * .6 * .6;
        // The spatial bend peaks at 40% progress and is flat at both ends.
        const double position = amplitude_ * u * u * r * r * r / normalization;
        const auto variation = variations_.sample(now, u, remaining);
        // Timeout is a safety envelope, not the clock driving the acquisition.
        const double fade = std::clamp((duration_ - elapsed) / (duration_ * .25), 0.0, 1.0);
        const double envelope = fade * fade * (3 - 2 * fade);
        const double x = (normal_x_ * position + variation.x) * envelope;
        const double y = (normal_y_ * position + variation.y) * envelope;
        const double rate_x = dt > 0 ? (x - previous_x_) / dt : 0;
        const double rate_y = dt > 0 ? (y - previous_y_) / dt : 0;
        previous_x_ = x;
        previous_y_ = y;
        previous_tick_ = now;
        const double correction_scale = 1 + (variation.correction_scale - 1) * envelope;
        result = {x, y, rate_x, rate_y, u,
                  std::hypot(x, y) > 1e-6 || std::hypot(rate_x, rate_y) > 1e-6 || correction_scale > 1.0001,
                  correction_scale};
        return result;
    }

private:
    std::uint64_t epoch_ = 0;
    SteadyClock::time_point start_{};
    SteadyClock::time_point previous_tick_{};
    double amplitude_ = 0, normal_x_ = 0, normal_y_ = 0, duration_ = .22;
    double direction_x_ = 0, direction_y_ = 0, distance_ = 0, finish_distance_ = 0;
    double progress_ = 0, goal_ = 0, previous_x_ = 0, previous_y_ = 0;
    bool planned_ = false;
    CalibratedMotionVariations variations_;
};

}  // namespace delta
