#pragma once

#include "delta/config.hpp"
#include "delta/core.hpp"
#include "delta/calibrated_control.hpp"

#include <algorithm>
#include <cmath>

namespace delta {

// The live output-stage legacy recoil integration, independent of device I/O.
inline double legacyRecoilRate(const RuntimeConfig& runtime) {
    return std::abs(runtime.recoil_compensation_y_rate_px_s) > 1e-6F
        ? static_cast<double>(runtime.recoil_compensation_y_rate_px_s)
        : static_cast<double>(runtime.recoil_compensation_y_px) * 120.0;
}

inline bool legacyRecoilEnabled(const RuntimeConfig& runtime) {
    return runtime.legacy_recoil_output_enable && runtime.recoil_mode == RecoilMode::Legacy &&
        std::abs(legacyRecoilRate(runtime)) > 1e-6;
}

// An enabled recoil source moves the aim point while tracking owns output.
// The explicit virtual switch also supports the historical virtual-only mode.
inline bool recoilAimOffsetEnabled(const RuntimeConfig& runtime) {
    return runtime.recoil_virtual_aim_offset_enable || legacyRecoilEnabled(runtime) ||
        runtime.recoil_mode == RecoilMode::AdvancedProfile;
}

inline bool recoilTrackingOwnsOutput(const RuntimeConfig& runtime, bool target_ready,
                                     bool engaged) {
    return !calibratedControlActive(runtime) && recoilAimOffsetEnabled(runtime) && target_ready && engaged;
}

inline bool calibratedLegacyRecoilEnabled(const RuntimeConfig& runtime) {
    return calibratedControlActive(runtime) && runtime.recoil_mode == RecoilMode::Legacy &&
        (runtime.legacy_recoil_output_enable || runtime.recoil_virtual_aim_offset_enable) &&
        std::abs(legacyRecoilRate(runtime)) > 1e-6;
}

struct RecoilOutputResult {
    int dx = 0, dy = 0;
    int recoil_dx = 0, recoil_dy = 0;
};

// Recoil is a feed-forward output, not an error to multiply by controller gain.
// Allocate its bounded contribution first; tracking gets the remaining range.
inline RecoilOutputResult mixRecoilOutput(const RuntimeConfig& runtime, int dx, int dy,
                                          int recoil_dx, int recoil_dy) {
    recoil_dx = clamp(recoil_dx, -runtime.raw_max_step_x, runtime.raw_max_step_x);
    recoil_dy = clamp(recoil_dy, -runtime.raw_max_step_y, runtime.raw_max_step_y);
    return {clamp(dx + recoil_dx, -runtime.raw_max_step_x, runtime.raw_max_step_x),
        clamp(dy + recoil_dy, -runtime.raw_max_step_y, runtime.raw_max_step_y), recoil_dx, recoil_dy};
}

class LegacyRecoilOutput {
public:
    int step(const RuntimeConfig& runtime, bool virtual_active, bool target_detected,
             bool trigger_pressed, bool trigger_will_click, SteadyClock::time_point now,
             bool tracking_only_enabled = false) {
        if (virtual_active || (!legacyRecoilEnabled(runtime) && !tracking_only_enabled) || !target_detected ||
            !(trigger_pressed || trigger_will_click)) {
            carry_y_ = 0;
            last_tick_ = {};
            return 0;
        }
        if (last_tick_ != SteadyClock::time_point{}) {
            const auto dt = std::clamp(std::chrono::duration<double>(now - last_tick_).count(), 0.0, .05);
            carry_y_ += legacyRecoilRate(runtime) * dt;
        }
        last_tick_ = now;
        const int step = static_cast<int>(carry_y_);
        carry_y_ -= step;
        return step;
    }

private:
    double carry_y_ = 0;
    SteadyClock::time_point last_tick_{};
};

}  // namespace delta
