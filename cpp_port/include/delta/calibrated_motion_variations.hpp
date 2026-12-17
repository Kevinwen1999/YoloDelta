#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>

#include "delta/config.hpp"
#include "delta/core.hpp"

namespace delta {

struct CalibratedMotionVariationConfig {
    bool fitts = false, overshoot = false, drift = false, tremor = false, noise = false;
    double fitts_a_ms = 0, fitts_b_ms = 0, fallback_width = 10;
    double overshoot_probability = .15, ou_sigma = .2, tremor_amplitude = .15;
    double signal_noise = .02, sample_interval_ms = 3.4, response_time_s = .08;
    bool operator==(const CalibratedMotionVariationConfig&) const = default;
};

inline CalibratedMotionVariationConfig calibratedMotionVariations(const RuntimeConfig& runtime) {
    return {runtime.calibrated_human_fitts_enable, runtime.calibrated_human_overshoot_enable,
        runtime.calibrated_human_drift_enable, runtime.calibrated_human_tremor_enable,
        runtime.calibrated_human_noise_enable, runtime.predictive_pid_human_fitts_a_ms,
        runtime.predictive_pid_human_fitts_b_ms, runtime.predictive_pid_human_target_width_px,
        runtime.predictive_pid_human_overshoot_probability, runtime.predictive_pid_human_ou_sigma,
        runtime.predictive_pid_human_tremor_amplitude_px, runtime.predictive_pid_human_signal_noise,
        runtime.predictive_pid_human_sample_interval_ms, runtime.calibrated_response_time_s};
}

// Optional acquisition-only variations. Everything is a bounded reference in
// screen pixels; this module never changes dispatch cadence or records delivery.
class CalibratedMotionVariations {
public:
    struct Sample {
        double x = 0, y = 0, correction_scale = 1;
    };

    void begin(std::uint64_t seed, SteadyClock::time_point now, double distance,
               double width, double direction_x, double direction_y,
               CalibratedMotionVariationConfig config) {
        *this = {};
        config_ = config;
        random_.seed(seed);
        start_ = previous_tick_ = next_sample_ = last_noise_tick_ = now;
        distance_ = distance;
        width_ = std::max(1.0, width);
        direction_x_ = direction_x;
        direction_y_ = direction_y;
        limit_ = std::min(2.0, width_ * .05);
        if (config.fitts) {
            const double time_ms = bounded(config.fitts_a_ms, 0, 1000, 0) +
                bounded(config.fitts_b_ms, 0, 1000, 0) * std::log2(1 + distance / width_);
            // Only acquisition correction slows; target-velocity feedforward
            // stays intact. Never exceed twice the calibrated correction time.
            correction_scale_ = std::clamp(time_ms / (4000 * bounded(config.response_time_s, .02, 1, .08)), 1.0, 2.0);
        }
        if (config.overshoot && uniform() < bounded(config.overshoot_probability, 0, 1, 0)) {
            overshoot_px_ = std::min({distance * (.02 + .06 * uniform()), width_ * .15, 6.0});
        }
        frequency_ = 8 + 4 * uniform();
        phase_x_ = 2 * std::numbers::pi * uniform();
        phase_y_ = 2 * std::numbers::pi * uniform();
        tremor_amplitude_ = bounded(config.tremor_amplitude, 0, 1, 0) * (.5 + .5 * uniform());
    }

    bool holdingEndpoint() const { return overshoot_px_ > 0 && !returned_; }

    Sample sample(SteadyClock::time_point now, double progress, double remaining) {
        Sample result;
        if (!(config_.fitts || config_.overshoot || config_.drift || config_.tremor || config_.noise)) return result;
        const double elapsed = std::chrono::duration<double>(now - start_).count();
        const double dt = std::clamp(std::chrono::duration<double>(now - previous_tick_).count(), 0.0, .05);
        const double envelope = 16 * progress * progress * (1 - progress) * (1 - progress);
        const double speed_px_ms = dt > 0 ? std::clamp((progress - previous_progress_) * distance_ / (dt * 1000), 0.0, 10.0) : 0;
        if ((config_.noise || config_.drift) && now >= next_sample_) {
            const double interval = std::clamp(std::gamma_distribution<double>(3.5,
                bounded(config_.sample_interval_ms, .1, 25, 3.4) / 3.5)(random_), 2.0, 25.0) / 1000;
            next_sample_ = now + std::chrono::duration_cast<SteadyClock::duration>(std::chrono::duration<double>(interval));
            if (config_.drift) {
                const double sample_dt = std::clamp(std::chrono::duration<double>(now - last_noise_tick_).count(), 0.0, .05);
                const double decay = std::exp(-3.5 * sample_dt);
                const double deviation = bounded(config_.ou_sigma, 0, 5, 0) * std::sqrt((1 - decay * decay) / 7);
                ou_x_ = std::clamp(ou_x_ * decay + deviation * normal(), -limit_, limit_);
                ou_y_ = std::clamp(ou_y_ * decay + deviation * normal(), -limit_, limit_);
            }
            if (config_.noise) {
                const double deviation = bounded(config_.signal_noise, 0, 2, 0) * speed_px_ms;
                noise_target_x_ = std::clamp(deviation * normal(), -limit_, limit_);
                noise_target_y_ = std::clamp(deviation * normal(), -limit_, limit_);
            }
            last_noise_tick_ = now;
        }
        drift_x_ += (ou_x_ - drift_x_) * (1 - std::exp(-dt / .04));
        drift_y_ += (ou_y_ - drift_y_) * (1 - std::exp(-dt / .04));
        noise_x_ += (noise_target_x_ - noise_x_) * (1 - std::exp(-dt / .02));
        noise_y_ += (noise_target_y_ - noise_y_) * (1 - std::exp(-dt / .02));
        const double phase = 2 * std::numbers::pi * frequency_ * elapsed;
        const double tremor_x = config_.tremor ? tremor_amplitude_ * std::sin(phase + phase_x_) : 0;
        const double tremor_y = config_.tremor ? tremor_amplitude_ * std::sin(phase + phase_y_) : 0;
        result.x = std::clamp(drift_x_ + noise_x_ + tremor_x, -limit_, limit_) * envelope;
        result.y = std::clamp(drift_y_ + noise_y_ + tremor_y, -limit_, limit_) * envelope;

        double overshoot = overshoot_px_ * smooth((progress - .55) / .4);
        if (overshoot_px_ > 0 && remaining <= -overshoot_px_ * .6 && return_started_ == SteadyClock::time_point{})
            return_started_ = now;
        if (return_started_ != SteadyClock::time_point{}) {
            const double recovery = std::chrono::duration<double>(now - return_started_).count() / .10;
            overshoot *= 1 - smooth(recovery);
            returned_ = recovery >= 1;
        }
        result.x -= direction_x_ * overshoot;
        result.y -= direction_y_ * overshoot;
        result.correction_scale = 1 + (correction_scale_ - 1) * (1 - smooth(progress));
        previous_progress_ = progress;
        previous_tick_ = now;
        return result;
    }

private:
    static double bounded(double x, double low, double high, double fallback) {
        return std::isfinite(x) ? std::clamp(x, low, high) : fallback;
    }
    static double smooth(double x) { x = std::clamp(x, 0.0, 1.0); return x * x * (3 - 2 * x); }
    double uniform() { return std::uniform_real_distribution<double>(0, 1)(random_); }
    double normal() { return std::normal_distribution<double>(0, 1)(random_); }
    CalibratedMotionVariationConfig config_{};
    std::mt19937_64 random_{};
    SteadyClock::time_point start_{}, previous_tick_{}, next_sample_{}, last_noise_tick_{}, return_started_{};
    double distance_ = 0, width_ = 1, direction_x_ = 0, direction_y_ = 0;
    double correction_scale_ = 1, limit_ = 0, overshoot_px_ = 0;
    double frequency_ = 10, phase_x_ = 0, phase_y_ = 0, tremor_amplitude_ = 0;
    double ou_x_ = 0, ou_y_ = 0, drift_x_ = 0, drift_y_ = 0;
    double noise_target_x_ = 0, noise_target_y_ = 0, noise_x_ = 0, noise_y_ = 0;
    double previous_progress_ = 0;
    bool returned_ = false;
};

}  // namespace delta
