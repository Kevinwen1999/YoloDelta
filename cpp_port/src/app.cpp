#include "delta/app.hpp"
#include "delta/dispatch.hpp"
#include "delta/timing.hpp"
#include "delta/capture_focus.hpp"
#include "delta/detection_dampening.hpp"
#include "delta/mouse_suppression.hpp"
#include "delta/predictive_pid.hpp"
#include "delta/sigma_drift.hpp"
#include "delta/recoil_aim_offset.hpp"
#include "delta/recoil_output.hpp"
#include "delta/target_association.hpp"
#include "delta/target_guard.hpp"
#include "delta/target_lead.hpp"
#include "delta/triggerbot.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#if defined(_WIN32)
#include <windows.h>
#include <timeapi.h>
#endif

namespace delta {

struct RuntimePerfWindow {
    std::mutex mutex;
    SteadyClock::time_point window_start{SteadyClock::now()};
    std::uint64_t capture_frames = 0;
    std::uint64_t capture_none = 0;
    double capture_grab_s = 0.0;
    double capture_acquire_s = 0.0;
    double capture_d3d_copy_s = 0.0;
    double capture_d3d_sync_s = 0.0;
    double capture_cuda_copy_s = 0.0;
    double capture_cpu_copy_s = 0.0;
    double capture_cached_reuse_s = 0.0;
    std::uint64_t capture_cached_frames = 0;
    std::uint64_t capture_cached_skipped = 0;
    std::uint64_t capture_desktop_updates = 0;
    std::uint64_t capture_pointer_only = 0;
    std::uint64_t capture_rects_coalesced = 0;
    std::uint64_t capture_accumulated_frames_sum = 0;
    std::uint32_t capture_accumulated_frames_max = 0;
    double capture_present_interval_s = 0.0;
    std::uint64_t capture_present_interval_samples = 0;
    double capture_output_refresh_hz = 0.0;

    std::uint64_t infer_frames = 0;
    std::uint64_t infer_stale = 0;
    std::uint64_t infer_found = 0;
    double infer_loop_s = 0.0;
    double infer_frame_age_s = 0.0;
    double infer_frame_age_max_s = 0.0;
    double infer_select_s = 0.0;
    double infer_tracker_update_s = 0.0;
    double infer_aim_predict_s = 0.0;
    double infer_aim_pid_s = 0.0;
    double infer_aim_sync_s = 0.0;
    double infer_preview_s = 0.0;
    double infer_queue_s = 0.0;
    std::uint64_t infer_backend_samples = 0;
    double infer_backend_pre_s = 0.0;
    double infer_backend_exec_s = 0.0;
    double infer_backend_post_s = 0.0;
    std::uint64_t infer_cmd_samples = 0;
    double infer_cmd_latency_s = 0.0;
    std::uint64_t kalman_samples = 0;
    double kalman_residual_px = 0.0;
    double kalman_max_residual_px = 0.0;
    double kalman_prediction_age_s = 0.0;
    std::uint64_t kalman_predicted_only = 0;
    std::uint64_t kalman_snap = 0;

    std::uint64_t control_cmds = 0;
    std::uint64_t control_sent = 0;
    std::uint64_t control_fresh_sent = 0;
    std::uint64_t control_servo_sent = 0;
    std::uint64_t control_aim_due = 0;
    std::uint64_t control_aim_fresh_budget = 0;
    std::uint64_t control_aim_servo_budget = 0;
    std::uint64_t control_aim_fresh_deferred = 0;
    std::uint64_t control_aim_zero = 0;
    std::uint64_t control_servo_zero = 0;
    std::uint64_t control_stale_drop = 0;
    std::uint64_t control_mode_drop = 0;
    double control_send_s = 0.0;
    double control_cmd_age_s = 0.0;
    double control_total_latency_s = 0.0;
    std::uint64_t control_latency_samples = 0;
    double control_total_latency_full_s = 0.0;
    std::uint64_t control_latency_full_samples = 0;
    double control_total_apply_latency_s = 0.0;
    std::uint64_t control_apply_latency_samples = 0;
    double control_total_apply_latency_full_s = 0.0;
    std::uint64_t control_apply_latency_full_samples = 0;
    double control_fresh_latency_s = 0.0;
    std::uint64_t control_fresh_latency_samples = 0;
    double control_fresh_latency_full_s = 0.0;
    std::uint64_t control_fresh_latency_full_samples = 0;
    double control_fresh_apply_latency_s = 0.0;
    std::uint64_t control_fresh_apply_latency_samples = 0;
    double control_fresh_apply_latency_full_s = 0.0;
    std::uint64_t control_fresh_apply_latency_full_samples = 0;
    double control_servo_latency_s = 0.0;
    std::uint64_t control_servo_latency_samples = 0;
    double control_servo_latency_full_s = 0.0;
    std::uint64_t control_servo_latency_full_samples = 0;
    double control_servo_apply_latency_s = 0.0;
    std::uint64_t control_servo_apply_latency_samples = 0;
    double control_servo_apply_latency_full_s = 0.0;
    std::uint64_t control_servo_apply_latency_full_samples = 0;

    void reset(const SteadyClock::time_point now) {
        window_start = now;
        capture_frames = 0;
        capture_none = 0;
        capture_grab_s = 0.0;
        capture_acquire_s = 0.0;
        capture_d3d_copy_s = 0.0;
        capture_d3d_sync_s = 0.0;
        capture_cuda_copy_s = 0.0;
        capture_cpu_copy_s = 0.0;
        capture_cached_reuse_s = 0.0;
        capture_cached_frames = 0;
        capture_cached_skipped = 0;
        capture_desktop_updates = 0;
        capture_pointer_only = 0;
        capture_rects_coalesced = 0;
        capture_accumulated_frames_sum = 0;
        capture_accumulated_frames_max = 0;
        capture_present_interval_s = 0.0;
        capture_present_interval_samples = 0;
        capture_output_refresh_hz = 0.0;

        infer_frames = 0;
        infer_stale = 0;
        infer_found = 0;
        infer_loop_s = 0.0;
        infer_frame_age_s = 0.0;
        infer_frame_age_max_s = 0.0;
        infer_select_s = 0.0;
        infer_tracker_update_s = 0.0;
        infer_aim_predict_s = 0.0;
        infer_aim_pid_s = 0.0;
        infer_aim_sync_s = 0.0;
        infer_preview_s = 0.0;
        infer_queue_s = 0.0;
        infer_backend_samples = 0;
        infer_backend_pre_s = 0.0;
        infer_backend_exec_s = 0.0;
        infer_backend_post_s = 0.0;
        infer_cmd_samples = 0;
        infer_cmd_latency_s = 0.0;
        kalman_samples = 0;
        kalman_residual_px = 0.0;
        kalman_max_residual_px = 0.0;
        kalman_prediction_age_s = 0.0;
        kalman_predicted_only = 0;
        kalman_snap = 0;

        control_cmds = 0;
        control_sent = 0;
        control_fresh_sent = 0;
        control_servo_sent = 0;
        control_aim_due = 0;
        control_aim_fresh_budget = 0;
        control_aim_servo_budget = 0;
        control_aim_fresh_deferred = 0;
        control_aim_zero = 0;
        control_servo_zero = 0;
        control_stale_drop = 0;
        control_mode_drop = 0;
        control_send_s = 0.0;
        control_cmd_age_s = 0.0;
        control_total_latency_s = 0.0;
        control_latency_samples = 0;
        control_total_latency_full_s = 0.0;
        control_latency_full_samples = 0;
        control_total_apply_latency_s = 0.0;
        control_apply_latency_samples = 0;
        control_total_apply_latency_full_s = 0.0;
        control_apply_latency_full_samples = 0;
        control_fresh_latency_s = 0.0;
        control_fresh_latency_samples = 0;
        control_fresh_latency_full_s = 0.0;
        control_fresh_latency_full_samples = 0;
        control_fresh_apply_latency_s = 0.0;
        control_fresh_apply_latency_samples = 0;
        control_fresh_apply_latency_full_s = 0.0;
        control_fresh_apply_latency_full_samples = 0;
        control_servo_latency_s = 0.0;
        control_servo_latency_samples = 0;
        control_servo_latency_full_s = 0.0;
        control_servo_latency_full_samples = 0;
        control_servo_apply_latency_s = 0.0;
        control_servo_apply_latency_samples = 0;
        control_servo_apply_latency_full_s = 0.0;
        control_servo_apply_latency_full_samples = 0;
    }
};

namespace {

constexpr auto kToggleCooldown = std::chrono::milliseconds(200);
constexpr auto kControlIdleSleep = std::chrono::milliseconds(0);
constexpr auto kControlCommandWait = std::chrono::milliseconds(1);
constexpr auto kSideButtonKeySequenceIdleSleep = std::chrono::milliseconds(1);
constexpr auto kCaptureIdleSleep = std::chrono::milliseconds(1);
constexpr auto kInferenceIdleSleep = std::chrono::milliseconds(1);
constexpr auto kPerfLoopSleep = std::chrono::milliseconds(50);
constexpr double kPerfLogIntervalSeconds = 1.0;
constexpr double kCommandTimeoutSeconds = 0.10;
constexpr double kMaxFrameAgeSeconds = 0.05;
constexpr double kTargetTimeoutSeconds = 0.08;
constexpr float kMinTrackDt = 1.0F / 240.0F;
constexpr float kMaxTrackDt = 0.06F;
constexpr float kMaxTrackSpeedPxS = 1800.0F;
constexpr float kEgoMotionCompMaxPxS = kDispatchVelocityLimitPxS;
constexpr float kTargetLockMaxJump = 260.0F;
constexpr float kTrackerReinitMinIou = 0.35F;
constexpr float kAssocPredictDt = 0.02F;
constexpr float kAssocSpeedJumpGain = 0.05F;
constexpr float kAssocMaxJumpPad = 220.0F;
constexpr float kKalmanSnapMinPx = 120.0F;
constexpr float kKalmanSnapBoxScale = 1.25F;
constexpr int kKalmanServoWarmupMeasurements = 3;
constexpr bool kPerfLogWhenModeOff = true;

enum class ControlPerfKind {
    Other,
    Fresh,
    Servo,
};

bool risingEdge(const bool current, const bool previous) {
    return current && !previous;
}

double detectPrimaryDisplayRefreshHz() {
#if defined(_WIN32)
    DEVMODEW mode{};
    mode.dmSize = sizeof(mode);
    if (EnumDisplaySettingsW(nullptr, ENUM_CURRENT_SETTINGS, &mode)
        && mode.dmDisplayFrequency > 1
        && mode.dmDisplayFrequency <= 1000) {
        return static_cast<double>(mode.dmDisplayFrequency);
    }
#endif
    return 0.0;
}

double secondsSince(const SystemClock::time_point since, const SystemClock::time_point now) {
    return std::chrono::duration<double>(now - since).count();
}

double secondsSince(const SteadyClock::time_point since, const SteadyClock::time_point now) {
    return std::chrono::duration<double>(now - since).count();
}

int aimModeBeepFrequency(const AimMode aim_mode) {
    switch (aim_mode) {
    case AimMode::Body: return 600;
    case AimMode::Hybrid: return 900;
    case AimMode::Head:
    default: return 1200;
    }
}

bool canReusePreviousTarget(
    const AimMode aim_mode,
    const bool using_head_candidates,
    const int prev_target_cls) {
    if (aim_mode == AimMode::Hybrid) {
        return prev_target_cls == (using_head_candidates ? 1 : 0);
    }
    return prev_target_cls == aimModeTargetClass(aim_mode);
}

std::pair<int, int> screenCenter(const StaticConfig& config) {
    return {config.screen_w / 2, config.screen_h / 2};
}

bool isTargetAimCommand(const CommandPacket& cmd) {
    return cmd.target_detected && !cmd.synthetic_recoil;
}

ControlPerfKind controlPerfKind(const CommandPacket& cmd) {
    if (cmd.synthetic_servo) {
        return ControlPerfKind::Servo;
    }
    if (isTargetAimCommand(cmd)) {
        return ControlPerfKind::Fresh;
    }
    return ControlPerfKind::Other;
}

float bboxIou(const std::array<int, 4>& a, const std::array<int, 4>& b) {
    const float ax1 = static_cast<float>(a[0]);
    const float ay1 = static_cast<float>(a[1]);
    const float ax2 = static_cast<float>(a[2]);
    const float ay2 = static_cast<float>(a[3]);
    const float bx1 = static_cast<float>(b[0]);
    const float by1 = static_cast<float>(b[1]);
    const float bx2 = static_cast<float>(b[2]);
    const float by2 = static_cast<float>(b[3]);
    const float ix1 = std::max(ax1, bx1);
    const float iy1 = std::max(ay1, by1);
    const float ix2 = std::min(ax2, bx2);
    const float iy2 = std::min(ay2, by2);
    const float iw = std::max(0.0F, ix2 - ix1);
    const float ih = std::max(0.0F, iy2 - iy1);
    const float inter = iw * ih;
    if (inter <= 0.0F) {
        return 0.0F;
    }
    const float area_a = std::max(0.0F, ax2 - ax1) * std::max(0.0F, ay2 - ay1);
    const float area_b = std::max(0.0F, bx2 - bx1) * std::max(0.0F, by2 - by1);
    const float denom = area_a + area_b - inter;
    return denom > 1e-6F ? (inter / denom) : 0.0F;
}

float pointToBoxDistance(const std::array<int, 4>& box, const float x, const float y) {
    const float x1 = static_cast<float>(box[0]);
    const float y1 = static_cast<float>(box[1]);
    const float x2 = static_cast<float>(box[2]);
    const float y2 = static_cast<float>(box[3]);
    const float dx = x < x1 ? (x1 - x) : (x > x2 ? x - x2 : 0.0F);
    const float dy = y < y1 ? (y1 - y) : (y > y2 ? y - y2 : 0.0F);
    return std::sqrt((dx * dx) + (dy * dy));
}

CaptureRegion buildCaptureRegion(
    const StaticConfig& config,
    const int center_x,
    const int center_y,
    const int crop_size) {
    const int size = clamp(crop_size > 0 ? crop_size : fixedCaptureCropSize(config), 1, std::min(config.screen_w, config.screen_h));
    const int width = size;
    const int height = size;
    return CaptureRegion{
        .left = clamp(center_x - (width / 2), 0, config.screen_w - width),
        .top = clamp(center_y - (height / 2), 0, config.screen_h - height),
        .width = width,
        .height = height,
    };
}

PIDSettleConfig buildPidSettleConfig(const RuntimeConfig& runtime) {
    return PIDSettleConfig{
        .enable = runtime.pid_settle_enable,
        .error_px = runtime.pid_settle_error_px,
        .threshold_min_scale = runtime.pid_settle_threshold_min_scale,
        .threshold_max_scale = runtime.pid_settle_threshold_max_scale,
        .stable_frames = runtime.pid_settle_stable_frames,
        .error_delta_px = runtime.pid_settle_error_delta_px,
        .pre_output_scale = runtime.pid_settle_pre_output_scale,
    };
}

LegacyPidConfig buildLegacyPidConfig(const RuntimeConfig& runtime) {
    return LegacyPidConfig{
        .kp = runtime.kp,
        .ki = runtime.ki,
        .kd = runtime.kd,
        .lock_error_px = runtime.legacy_pid_lock_error_px,
        .speed_multiplier = runtime.legacy_pid_speed_multiplier,
        .threshold_min_scale = runtime.legacy_pid_threshold_min_scale,
        .threshold_max_scale = runtime.legacy_pid_threshold_max_scale,
        .transition_sharpness = runtime.legacy_pid_transition_sharpness,
        .transition_midpoint = runtime.legacy_pid_transition_midpoint,
        .stable_frames = runtime.legacy_pid_stable_frames,
        .error_delta_px = runtime.legacy_pid_error_delta_px,
        .prelock_scale = runtime.legacy_pid_prelock_scale,
    };
}

float trackerVelocityAlpha(const RuntimeConfig& runtime) {
    return (runtime.tracking_strategy == TrackingStrategy::LegacyPid || runtime.tracking_strategy == TrackingStrategy::PredictivePid)
        ? 1.0F
        : runtime.tracking_velocity_alpha;
}

bool pidRuntimeSettingsChanged(const RuntimeConfig& lhs, const RuntimeConfig& rhs) {
    return lhs.pid_enable != rhs.pid_enable
        || lhs.kp != rhs.kp
        || lhs.ki != rhs.ki
        || lhs.kd != rhs.kd
        || lhs.integral_limit != rhs.integral_limit
        || lhs.anti_windup_gain != rhs.anti_windup_gain
        || lhs.derivative_alpha != rhs.derivative_alpha
        || lhs.output_limit != rhs.output_limit
        || lhs.pid_settle_enable != rhs.pid_settle_enable
        || lhs.pid_settle_error_px != rhs.pid_settle_error_px
        || lhs.pid_settle_threshold_min_scale != rhs.pid_settle_threshold_min_scale
        || lhs.pid_settle_threshold_max_scale != rhs.pid_settle_threshold_max_scale
        || lhs.pid_settle_stable_frames != rhs.pid_settle_stable_frames
        || lhs.pid_settle_error_delta_px != rhs.pid_settle_error_delta_px
        || lhs.pid_settle_pre_output_scale != rhs.pid_settle_pre_output_scale
        || lhs.legacy_pid_lock_error_px != rhs.legacy_pid_lock_error_px
        || lhs.legacy_pid_speed_multiplier != rhs.legacy_pid_speed_multiplier
        || lhs.legacy_pid_threshold_min_scale != rhs.legacy_pid_threshold_min_scale
        || lhs.legacy_pid_threshold_max_scale != rhs.legacy_pid_threshold_max_scale
        || lhs.legacy_pid_transition_sharpness != rhs.legacy_pid_transition_sharpness
        || lhs.legacy_pid_transition_midpoint != rhs.legacy_pid_transition_midpoint
        || lhs.legacy_pid_stable_frames != rhs.legacy_pid_stable_frames
        || lhs.legacy_pid_error_delta_px != rhs.legacy_pid_error_delta_px
        || lhs.legacy_pid_prelock_scale != rhs.legacy_pid_prelock_scale
        || lhs.predictive_pid_kp != rhs.predictive_pid_kp
        || lhs.calibrated_control_enable != rhs.calibrated_control_enable
        || lhs.calibrated_pixels_per_count_x != rhs.calibrated_pixels_per_count_x
        || lhs.calibrated_pixels_per_count_y != rhs.calibrated_pixels_per_count_y
        || lhs.calibrated_response_time_s != rhs.calibrated_response_time_s
        || lhs.calibrated_response_delay_ms != rhs.calibrated_response_delay_ms
        || lhs.calibrated_human_curve_scale != rhs.calibrated_human_curve_scale
        || lhs.calibrated_human_duration_ms != rhs.calibrated_human_duration_ms
        || lhs.calibrated_human_max_offset_px != rhs.calibrated_human_max_offset_px
        || lhs.calibrated_human_fitts_enable != rhs.calibrated_human_fitts_enable
        || lhs.calibrated_human_overshoot_enable != rhs.calibrated_human_overshoot_enable
        || lhs.calibrated_human_drift_enable != rhs.calibrated_human_drift_enable
        || lhs.calibrated_human_tremor_enable != rhs.calibrated_human_tremor_enable
        || lhs.calibrated_human_noise_enable != rhs.calibrated_human_noise_enable
        || lhs.display_rate_servo_enable != rhs.display_rate_servo_enable
        || lhs.mouse_output_method != rhs.mouse_output_method
        || lhs.sendinput_gain_x != rhs.sendinput_gain_x
        || lhs.sendinput_gain_y != rhs.sendinput_gain_y
        || lhs.predictive_pid_ki != rhs.predictive_pid_ki
        || lhs.predictive_pid_kd != rhs.predictive_pid_kd
        || lhs.predictive_pid_pred_weight_x != rhs.predictive_pid_pred_weight_x
        || lhs.predictive_pid_pred_weight_y != rhs.predictive_pid_pred_weight_y
        || lhs.predictive_pid_init_scale != rhs.predictive_pid_init_scale
        || lhs.predictive_pid_ramp_time_s != rhs.predictive_pid_ramp_time_s
        || lhs.predictive_pid_integral_limit != rhs.predictive_pid_integral_limit
        || lhs.predictive_pid_derivative_limit != rhs.predictive_pid_derivative_limit
        || lhs.predictive_pid_output_limit != rhs.predictive_pid_output_limit
        || lhs.predictive_pid_velocity_alpha != rhs.predictive_pid_velocity_alpha
        || lhs.predictive_pid_acceleration_alpha != rhs.predictive_pid_acceleration_alpha
        || lhs.predictive_pid_max_velocity_px_s != rhs.predictive_pid_max_velocity_px_s
        || lhs.predictive_pid_max_acceleration_px_s != rhs.predictive_pid_max_acceleration_px_s
        || lhs.predictive_pid_reverse_gate_px != rhs.predictive_pid_reverse_gate_px
        || lhs.predictive_pid_reverse_scale != rhs.predictive_pid_reverse_scale
        || lhs.predictive_pid_prediction_error_scale != rhs.predictive_pid_prediction_error_scale
        || lhs.predictive_pid_prediction_min_px != rhs.predictive_pid_prediction_min_px
        || lhs.predictive_pid_prediction_max_px != rhs.predictive_pid_prediction_max_px
        || lhs.predictive_pid_latency_comp_enable != rhs.predictive_pid_latency_comp_enable
        || lhs.predictive_pid_latency_auto_enable != rhs.predictive_pid_latency_auto_enable
        || lhs.predictive_pid_latency_bias_s != rhs.predictive_pid_latency_bias_s
        || lhs.predictive_pid_latency_max_s != rhs.predictive_pid_latency_max_s
        || lhs.predictive_pid_deadzone_enable != rhs.predictive_pid_deadzone_enable
        || lhs.predictive_pid_deadzone_enter_px != rhs.predictive_pid_deadzone_enter_px
        || lhs.predictive_pid_deadzone_exit_px != rhs.predictive_pid_deadzone_exit_px
        || lhs.predictive_pid_deadzone_enter_ratio != rhs.predictive_pid_deadzone_enter_ratio
        || lhs.predictive_pid_deadzone_exit_ratio != rhs.predictive_pid_deadzone_exit_ratio
        || lhs.predictive_pid_human_motion_enable != rhs.predictive_pid_human_motion_enable
        || lhs.predictive_pid_human_fitts_a_ms != rhs.predictive_pid_human_fitts_a_ms
        || lhs.predictive_pid_human_fitts_b_ms != rhs.predictive_pid_human_fitts_b_ms
        || lhs.predictive_pid_human_target_width_px != rhs.predictive_pid_human_target_width_px
        || lhs.predictive_pid_human_overshoot_probability != rhs.predictive_pid_human_overshoot_probability
        || lhs.predictive_pid_human_curvature_scale != rhs.predictive_pid_human_curvature_scale
        || lhs.predictive_pid_human_ou_sigma != rhs.predictive_pid_human_ou_sigma
        || lhs.predictive_pid_human_tremor_amplitude_px != rhs.predictive_pid_human_tremor_amplitude_px
        || lhs.predictive_pid_human_signal_noise != rhs.predictive_pid_human_signal_noise
        || lhs.predictive_pid_human_sample_interval_ms != rhs.predictive_pid_human_sample_interval_ms;
}

bool trackerRuntimeSettingsChanged(const RuntimeConfig& lhs, const RuntimeConfig& rhs) {
    return lhs.tracking_strategy != rhs.tracking_strategy
        || lhs.kalman_prediction_enable != rhs.kalman_prediction_enable
        || lhs.kalman_process_noise != rhs.kalman_process_noise
        || lhs.kalman_measurement_noise != rhs.kalman_measurement_noise;
}

bool sameThirdPersonCaptureOffset(const ThirdPersonCaptureOffset& lhs, const ThirdPersonCaptureOffset& rhs) {
    return lhs.active == rhs.active
        && lhs.x_px == rhs.x_px
        && lhs.y_px == rhs.y_px;
}

bool detectionDampeningRuntimeSettingsChanged(const RuntimeConfig& lhs, const RuntimeConfig& rhs) {
    return lhs.detection_dampening_enable != rhs.detection_dampening_enable
        || calibratedControlActive(lhs)!=calibratedControlActive(rhs)
        || ((calibratedControlActive(lhs)||calibratedControlActive(rhs))
            && (lhs.calibrated_pixels_per_count_x!=rhs.calibrated_pixels_per_count_x
                || lhs.calibrated_pixels_per_count_y!=rhs.calibrated_pixels_per_count_y
                || lhs.calibrated_response_delay_ms!=rhs.calibrated_response_delay_ms
                || lhs.mouse_output_method!=rhs.mouse_output_method
                || lhs.sendinput_gain_x!=rhs.sendinput_gain_x || lhs.sendinput_gain_y!=rhs.sendinput_gain_y))
        || lhs.detection_dampening_stable_frames != rhs.detection_dampening_stable_frames
        || lhs.motion_stability_enable != rhs.motion_stability_enable
        || lhs.motion_identity_enable != rhs.motion_identity_enable
        || lhs.motion_max_speed_px_s != rhs.motion_max_speed_px_s
        || lhs.motion_residual_scale != rhs.motion_residual_scale
        || lhs.motion_confirmation_window_ms != rhs.motion_confirmation_window_ms
        || lhs.motion_prediction_timeout_ms != rhs.motion_prediction_timeout_ms
        || lhs.motion_prediction_max_displacement_px != rhs.motion_prediction_max_displacement_px
        || lhs.motion_match_margin != rhs.motion_match_margin;
}

DebugPreviewSnapshot makeInactiveDebugPreviewSnapshot(
    const CaptureRegion& capture_region,
    const std::pair<int, int> center) {
    DebugPreviewSnapshot snapshot{};
    snapshot.capture_region = capture_region;
    snapshot.screen_center = center;
    return snapshot;
}

DebugPreviewSnapshot makeDebugPreviewSnapshot(
    const CaptureRegion& capture_region,
    const std::pair<int, int> center,
    const std::vector<Detection>& detections,
    const std::optional<Detection>& selected_detection = std::nullopt) {
    DebugPreviewSnapshot snapshot{};
    snapshot.active = true;
    snapshot.capture_region = capture_region;
    snapshot.screen_center = center;
    snapshot.detections.reserve(detections.size());
    for (const auto& detection : detections) {
        snapshot.detections.push_back(DebugPreviewDetection{
            .bbox = detection.bbox,
            .cls = detection.cls,
            .conf = detection.conf,
            .selected = selected_detection.has_value()
                && selected_detection->bbox == detection.bbox
                && selected_detection->cls == detection.cls
                && std::abs(selected_detection->conf - detection.conf) <= 1e-6F,
        });
    }
    return snapshot;
}

void clearAimStateLocked(
    SharedState& shared,
    const std::pair<int, int> center,
    const TrackingStrategy strategy,
    const int capture_crop_size,
    const bool adaptive_capture_crop_active,
    const RuntimeConfig& runtime) {
    shared.target_found = false;
    shared.target_cls = -1;
    shared.target_speed = 0.0F;
    shared.pid_settled = false;
    shared.pid_settle_error_metric_px = 0.0F;
    shared.pid_settle_threshold_px = 0.0F;
    shared.lead_active = false;
    shared.lead_time_ms = 0.0F;
    shared.kalman_prediction_enable = false;
    shared.kalman_residual_px = 0.0F;
    shared.kalman_max_residual_px = 0.0F;
    shared.kalman_prediction_age_ms = 0.0F;
    shared.kalman_predicted_only_frames = 0;
    shared.kalman_snap_count = 0;
    shared.predictive_pid_latency_ms = 0.0F;
    shared.predictive_pid_horizon_ms = 0.0F;
    shared.predictive_pid_deadzone_active = false;
    shared.target_association_enable = false;
    shared.target_association_active_id = -1;
    shared.target_association_track_count = 0;
    shared.target_association_locked = false;
    shared.target_association_missing = false;
    shared.target_association_switch_count = 0;
    shared.detection_dampening_ready = !runtime.detection_dampening_enable;
    shared.detection_dampening_streak = 0;
    shared.detection_dampening_required_frames = std::max(1, runtime.detection_dampening_stable_frames);
    shared.recoil_virtual_active = false;
    shared.recoil_virtual_dx = 0;
    shared.recoil_virtual_dy = 0;
    shared.aim_dx = 0;
    shared.aim_dy = 0;
    shared.last_target_full = center;
    shared.capture_focus_full = center;
    shared.adaptive_capture_crop_size = capture_crop_size;
    shared.adaptive_capture_crop_active = adaptive_capture_crop_active;
    shared.target_time = {};
    shared.display_rate_servo = {};
    shared.tracking_strategy = trackingStrategyName(strategy);
}

void resetEgoMotionStateLocked(SharedState& shared) {
    shared.ctrl_sent_vx_ema.store(0.0F, std::memory_order_relaxed);
    shared.ctrl_sent_vy_ema.store(0.0F, std::memory_order_relaxed);
    shared.ctrl_last_send_tick = {};
}

void decayEgoMotionStateLocked(SharedState& shared) {
    decayDispatchFeedbackLocked(shared);
}

struct InferenceAppTimings {
    double select_s = 0.0;
    double tracker_update_s = 0.0;
    double aim_predict_s = 0.0;
    double aim_pid_s = 0.0;
    double aim_sync_s = 0.0;
    double preview_s = 0.0;
    double queue_s = 0.0;
};

std::optional<StickyTargetPick> pickAssociatedStickyTarget(
    const std::vector<Detection>& detections,
    const int center_x,
    const int center_y,
    const std::pair<float, float>& assoc_ref,
    const float assoc_limit,
    const std::optional<std::pair<float, float>>& locked_point,
    const std::optional<std::array<int, 4>>& last_target_bbox,
    const float sticky_bias_px) {
    StickyTargetPick result{};
    bool found_any = false;
    int locked_idx = -1;
    float best_locked_distance = std::numeric_limits<float>::max();

    for (int i = 0; i < static_cast<int>(detections.size()); ++i) {
        const auto& detection = detections[static_cast<size_t>(i)];
        const bool near_ref = pointToBoxDistance(detection.bbox, assoc_ref.first, assoc_ref.second) <= assoc_limit;
        const bool overlaps_prev = last_target_bbox.has_value()
            && bboxIou(detection.bbox, *last_target_bbox) >= kTrackerReinitMinIou;
        if (!(near_ref || overlaps_prev)) {
            continue;
        }
        found_any = true;
        if (!locked_point.has_value()) {
            continue;
        }
        const float dx = detection.x - locked_point->first;
        const float dy = detection.y - locked_point->second;
        const float locked_distance = std::sqrt((dx * dx) + (dy * dy));
        if (locked_distance < best_locked_distance) {
            best_locked_distance = locked_distance;
            locked_idx = i;
        }
    }

    if (!found_any) {
        return std::nullopt;
    }

    float best_score = std::numeric_limits<float>::max();
    float best_anchor_score = std::numeric_limits<float>::max();
    float best_conf = -1.0F;
    int best_idx = -1;

    for (int i = 0; i < static_cast<int>(detections.size()); ++i) {
        const auto& detection = detections[static_cast<size_t>(i)];
        const bool near_ref = pointToBoxDistance(detection.bbox, assoc_ref.first, assoc_ref.second) <= assoc_limit;
        const bool overlaps_prev = last_target_bbox.has_value()
            && bboxIou(detection.bbox, *last_target_bbox) >= kTrackerReinitMinIou;
        if (!(near_ref || overlaps_prev)) {
            continue;
        }

        float score = pointToBoxDistance(detection.bbox, static_cast<float>(center_x), static_cast<float>(center_y));
        const float anchor_score = std::sqrt(
            ((detection.x - static_cast<float>(center_x)) * (detection.x - static_cast<float>(center_x)))
            + ((detection.y - static_cast<float>(center_y)) * (detection.y - static_cast<float>(center_y))));
        if (i == locked_idx) {
            score -= sticky_bias_px;
        }
        if (
            score < best_score
            || (
                std::abs(score - best_score) <= 1e-6F
                && (
                    anchor_score < best_anchor_score
                    || (std::abs(anchor_score - best_anchor_score) <= 1e-6F && detection.conf > best_conf)
                )
            )
        ) {
            best_idx = i;
            best_score = score;
            best_anchor_score = anchor_score;
            best_conf = detection.conf;
        }
    }

    if (best_idx < 0) {
        return std::nullopt;
    }
    result.detection = detections[static_cast<size_t>(best_idx)];
    result.switched = locked_idx >= 0 && best_idx != locked_idx;
    return result;
}

struct PerfLogSnapshot {
    double elapsed_s = 0.0;
    double cap_fps = 0.0;
    double fresh_capture_fps = 0.0;
    double cap_grab_ms = 0.0;
    double cap_acquire_ms = 0.0;
    double cap_d3d_copy_ms = 0.0;
    double cap_d3d_sync_ms = 0.0;
    double cap_cuda_copy_ms = 0.0;
    double cap_cpu_copy_ms = 0.0;
    double cap_cached_reuse_ms = 0.0;
    double cap_cached_rate = 0.0;
    std::uint64_t cap_cached_skipped = 0;
    std::uint64_t cap_none = 0;
    double cap_timeout_hz = 0.0;
    double cap_present_hz = 0.0;
    double cap_output_refresh_hz = 0.0;
    double cap_pointer_only_hz = 0.0;
    double cap_accum_frames_avg = 0.0;
    std::uint32_t cap_accum_frames_max = 0;
    double cap_rects_coalesced_rate = 0.0;
    double infer_fps = 0.0;
    double infer_loop_ms = 0.0;
    double infer_age_ms = 0.0;
    double infer_age_max_ms = 0.0;
    std::uint64_t infer_found = 0;
    std::uint64_t infer_stale = 0;
    double infer_lock_rate = 0.0;
    double infer_select_ms = 0.0;
    double infer_tracker_update_ms = 0.0;
    double infer_aim_predict_ms = 0.0;
    double infer_aim_pid_ms = 0.0;
    double infer_aim_sync_ms = 0.0;
    double infer_preview_ms = 0.0;
    double infer_queue_ms = 0.0;
    std::uint64_t infer_backend_samples = 0;
    double infer_backend_pre_ms = 0.0;
    double infer_backend_exec_ms = 0.0;
    double infer_backend_post_ms = 0.0;
    double infer_cmd_ms = 0.0;
    double kalman_residual_px = 0.0;
    double kalman_max_residual_px = 0.0;
    double kalman_prediction_age_ms = 0.0;
    std::uint64_t kalman_predicted_only = 0;
    std::uint64_t kalman_snap = 0;
    double control_send_hz = 0.0;
    double control_fresh_hz = 0.0;
    double control_servo_hz = 0.0;
    double control_send_ms = 0.0;
    double control_cmd_age_ms = 0.0;
    double control_total_latency_ms = 0.0;
    double control_total_latency_full_ms = 0.0;
    double control_total_apply_latency_ms = 0.0;
    double control_total_apply_latency_full_ms = 0.0;
    double control_fresh_latency_ms = 0.0;
    double control_fresh_latency_full_ms = 0.0;
    double control_fresh_apply_latency_ms = 0.0;
    double control_fresh_apply_latency_full_ms = 0.0;
    double control_servo_latency_ms = 0.0;
    double control_servo_latency_full_ms = 0.0;
    double control_servo_apply_latency_ms = 0.0;
    double control_servo_apply_latency_full_ms = 0.0;
    double control_aim_due_hz = 0.0;
    double control_aim_fresh_budget_hz = 0.0;
    double control_aim_servo_budget_hz = 0.0;
    double control_aim_fresh_deferred_hz = 0.0;
    double control_aim_zero_hz = 0.0;
    double control_servo_zero_hz = 0.0;
    std::uint64_t control_stale_drop = 0;
    std::uint64_t control_mode_drop = 0;
};

void recordCapturePerf(
    RuntimePerfWindow& perf,
    const double grab_s,
    const bool is_none,
    const std::optional<CaptureTimings>& timings = std::nullopt) {
    std::lock_guard<std::mutex> lock(perf.mutex);
    if (is_none) {
        ++perf.capture_none;
        return;
    }
    ++perf.capture_frames;
    perf.capture_grab_s += std::max(0.0, grab_s);
    if (timings.has_value()) {
        perf.capture_acquire_s += std::max(0.0, timings->acquire_s);
        perf.capture_d3d_copy_s += std::max(0.0, timings->d3d_copy_s);
        perf.capture_d3d_sync_s += std::max(0.0, timings->d3d_sync_s);
        perf.capture_cuda_copy_s += std::max(0.0, timings->cuda_copy_s);
        perf.capture_cpu_copy_s += std::max(0.0, timings->cpu_copy_s);
        perf.capture_cached_reuse_s += std::max(0.0, timings->cached_reuse_s);
        if (timings->used_cached_frame) {
            ++perf.capture_cached_frames;
        }
        if (timings->desktop_updated) {
            ++perf.capture_desktop_updates;
        }
        if (timings->pointer_only) {
            ++perf.capture_pointer_only;
        }
        if (timings->rects_coalesced) {
            ++perf.capture_rects_coalesced;
        }
        perf.capture_accumulated_frames_sum += timings->accumulated_frames;
        perf.capture_accumulated_frames_max = std::max(
            perf.capture_accumulated_frames_max,
            timings->accumulated_frames);
        if (timings->present_interval_s > 0.0) {
            perf.capture_present_interval_s += timings->present_interval_s;
            ++perf.capture_present_interval_samples;
        }
        if (timings->output_refresh_hz > 0.0) {
            perf.capture_output_refresh_hz = timings->output_refresh_hz;
        }
    }
}

void recordCaptureCachedSkip(RuntimePerfWindow& perf) {
    std::lock_guard<std::mutex> lock(perf.mutex);
    ++perf.capture_cached_skipped;
}

void recordInferencePerf(
    RuntimePerfWindow& perf,
    const double frame_age_s,
    const double loop_s,
    const bool stale_drop,
    const bool target_found,
    const InferenceAppTimings& app_timings,
    const InferenceTimings& timings,
    const std::optional<double> cmd_latency_s) {
    std::lock_guard<std::mutex> lock(perf.mutex);
    ++perf.infer_frames;
    perf.infer_loop_s += std::max(0.0, loop_s);
    perf.infer_frame_age_s += std::max(0.0, frame_age_s);
    perf.infer_frame_age_max_s = std::max(perf.infer_frame_age_max_s, std::max(0.0, frame_age_s));
    if (stale_drop) {
        ++perf.infer_stale;
    }
    if (target_found) {
        ++perf.infer_found;
    }
    perf.infer_select_s += std::max(0.0, app_timings.select_s);
    perf.infer_tracker_update_s += std::max(0.0, app_timings.tracker_update_s);
    perf.infer_aim_predict_s += std::max(0.0, app_timings.aim_predict_s);
    perf.infer_aim_pid_s += std::max(0.0, app_timings.aim_pid_s);
    perf.infer_aim_sync_s += std::max(0.0, app_timings.aim_sync_s);
    perf.infer_preview_s += std::max(0.0, app_timings.preview_s);
    perf.infer_queue_s += std::max(0.0, app_timings.queue_s);
    if (timings.preprocess_ms > 0.0 || timings.execute_ms > 0.0 || timings.postprocess_ms > 0.0) {
        ++perf.infer_backend_samples;
        perf.infer_backend_pre_s += timings.preprocess_ms / 1000.0;
        perf.infer_backend_exec_s += timings.execute_ms / 1000.0;
        perf.infer_backend_post_s += timings.postprocess_ms / 1000.0;
    }
    if (cmd_latency_s.has_value()) {
        ++perf.infer_cmd_samples;
        perf.infer_cmd_latency_s += std::max(0.0, *cmd_latency_s);
    }
}

void recordControlPerf(
    RuntimePerfWindow& perf,
    const ControlPerfKind kind,
    const double cmd_age_s,
    const bool sent,
    const double send_s,
    const bool stale_drop,
    const bool mode_drop,
    const std::optional<double> total_latency_s,
    const std::optional<double> total_latency_full_s,
    const std::optional<double> total_apply_latency_s,
    const std::optional<double> total_apply_latency_full_s) {
    std::lock_guard<std::mutex> lock(perf.mutex);
    ++perf.control_cmds;
    if (stale_drop) {
        ++perf.control_stale_drop;
    }
    if (mode_drop) {
        ++perf.control_mode_drop;
    }
    if (!sent) {
        return;
    }

    ++perf.control_sent;
    if (kind == ControlPerfKind::Fresh) {
        ++perf.control_fresh_sent;
    } else if (kind == ControlPerfKind::Servo) {
        ++perf.control_servo_sent;
    }
    perf.control_send_s += std::max(0.0, send_s);
    perf.control_cmd_age_s += std::max(0.0, cmd_age_s);
    if (total_latency_s.has_value()) {
        ++perf.control_latency_samples;
        perf.control_total_latency_s += std::max(0.0, *total_latency_s);
        if (kind == ControlPerfKind::Fresh) {
            ++perf.control_fresh_latency_samples;
            perf.control_fresh_latency_s += std::max(0.0, *total_latency_s);
        } else if (kind == ControlPerfKind::Servo) {
            ++perf.control_servo_latency_samples;
            perf.control_servo_latency_s += std::max(0.0, *total_latency_s);
        }
    }
    if (total_latency_full_s.has_value()) {
        ++perf.control_latency_full_samples;
        perf.control_total_latency_full_s += std::max(0.0, *total_latency_full_s);
        if (kind == ControlPerfKind::Fresh) {
            ++perf.control_fresh_latency_full_samples;
            perf.control_fresh_latency_full_s += std::max(0.0, *total_latency_full_s);
        } else if (kind == ControlPerfKind::Servo) {
            ++perf.control_servo_latency_full_samples;
            perf.control_servo_latency_full_s += std::max(0.0, *total_latency_full_s);
        }
    }
    if (total_apply_latency_s.has_value()) {
        ++perf.control_apply_latency_samples;
        perf.control_total_apply_latency_s += std::max(0.0, *total_apply_latency_s);
        if (kind == ControlPerfKind::Fresh) {
            ++perf.control_fresh_apply_latency_samples;
            perf.control_fresh_apply_latency_s += std::max(0.0, *total_apply_latency_s);
        } else if (kind == ControlPerfKind::Servo) {
            ++perf.control_servo_apply_latency_samples;
            perf.control_servo_apply_latency_s += std::max(0.0, *total_apply_latency_s);
        }
    }
    if (total_apply_latency_full_s.has_value()) {
        ++perf.control_apply_latency_full_samples;
        perf.control_total_apply_latency_full_s += std::max(0.0, *total_apply_latency_full_s);
        if (kind == ControlPerfKind::Fresh) {
            ++perf.control_fresh_apply_latency_full_samples;
            perf.control_fresh_apply_latency_full_s += std::max(0.0, *total_apply_latency_full_s);
        } else if (kind == ControlPerfKind::Servo) {
            ++perf.control_servo_apply_latency_full_samples;
            perf.control_servo_apply_latency_full_s += std::max(0.0, *total_apply_latency_full_s);
        }
    }
}

void recordAimSchedulerPerf(
    RuntimePerfWindow& perf,
    const bool due,
    const bool fresh_budget,
    const bool servo_budget,
    const bool fresh_deferred,
    const bool aim_zero,
    const bool servo_zero) {
    std::lock_guard<std::mutex> lock(perf.mutex);
    if (due) {
        ++perf.control_aim_due;
    }
    if (fresh_budget) {
        ++perf.control_aim_fresh_budget;
    }
    if (servo_budget) {
        ++perf.control_aim_servo_budget;
    }
    if (fresh_deferred) {
        ++perf.control_aim_fresh_deferred;
    }
    if (aim_zero) {
        ++perf.control_aim_zero;
    }
    if (servo_zero) {
        ++perf.control_servo_zero;
    }
}

void recordKalmanPerf(
    RuntimePerfWindow& perf,
    const TrackerDiagnostics& diagnostics,
    const bool predicted_only,
    const std::uint64_t snap_delta) {
    std::lock_guard<std::mutex> lock(perf.mutex);
    if (!diagnostics.kalman_active) {
        return;
    }
    ++perf.kalman_samples;
    perf.kalman_residual_px += std::max(0.0F, diagnostics.residual_px);
    perf.kalman_max_residual_px = std::max(perf.kalman_max_residual_px, static_cast<double>(diagnostics.residual_px));
    perf.kalman_prediction_age_s += std::max(0.0F, diagnostics.prediction_age_s);
    if (predicted_only) {
        ++perf.kalman_predicted_only;
    }
    perf.kalman_snap += snap_delta;
}

std::optional<PerfLogSnapshot> takePerfSnapshot(RuntimePerfWindow& perf, const double min_interval_s) {
    const auto now = SteadyClock::now();
    std::lock_guard<std::mutex> lock(perf.mutex);
    const double elapsed = secondsSince(perf.window_start, now);
    if (elapsed < min_interval_s) {
        return std::nullopt;
    }

    PerfLogSnapshot snapshot{};
    snapshot.elapsed_s = elapsed;
    snapshot.cap_fps = elapsed > 0.0 ? static_cast<double>(perf.capture_frames) / elapsed : 0.0;
    snapshot.cap_grab_ms = perf.capture_frames > 0 ? (perf.capture_grab_s * 1000.0 / static_cast<double>(perf.capture_frames)) : 0.0;
    snapshot.cap_acquire_ms = perf.capture_frames > 0 ? (perf.capture_acquire_s * 1000.0 / static_cast<double>(perf.capture_frames)) : 0.0;
    snapshot.cap_d3d_copy_ms = perf.capture_frames > 0 ? (perf.capture_d3d_copy_s * 1000.0 / static_cast<double>(perf.capture_frames)) : 0.0;
    snapshot.cap_d3d_sync_ms = perf.capture_frames > 0 ? (perf.capture_d3d_sync_s * 1000.0 / static_cast<double>(perf.capture_frames)) : 0.0;
    snapshot.cap_cuda_copy_ms = perf.capture_frames > 0 ? (perf.capture_cuda_copy_s * 1000.0 / static_cast<double>(perf.capture_frames)) : 0.0;
    snapshot.cap_cpu_copy_ms = perf.capture_frames > 0 ? (perf.capture_cpu_copy_s * 1000.0 / static_cast<double>(perf.capture_frames)) : 0.0;
    snapshot.cap_cached_reuse_ms = perf.capture_cached_frames > 0
        ? (perf.capture_cached_reuse_s * 1000.0 / static_cast<double>(perf.capture_cached_frames))
        : 0.0;
    snapshot.cap_cached_rate = perf.capture_frames > 0
        ? static_cast<double>(perf.capture_cached_frames) / static_cast<double>(perf.capture_frames)
        : 0.0;
    snapshot.cap_cached_skipped = perf.capture_cached_skipped;
    snapshot.fresh_capture_fps = snapshot.cap_fps * std::max(0.0, 1.0 - snapshot.cap_cached_rate);
    snapshot.cap_none = perf.capture_none;
    snapshot.cap_timeout_hz = elapsed > 0.0 ? static_cast<double>(perf.capture_none) / elapsed : 0.0;
    snapshot.cap_present_hz = perf.capture_present_interval_samples > 0
        ? 1.0 / (perf.capture_present_interval_s / static_cast<double>(perf.capture_present_interval_samples))
        : 0.0;
    snapshot.cap_output_refresh_hz = perf.capture_output_refresh_hz;
    snapshot.cap_pointer_only_hz = elapsed > 0.0 ? static_cast<double>(perf.capture_pointer_only) / elapsed : 0.0;
    snapshot.cap_accum_frames_avg = perf.capture_frames > 0
        ? static_cast<double>(perf.capture_accumulated_frames_sum) / static_cast<double>(perf.capture_frames)
        : 0.0;
    snapshot.cap_accum_frames_max = perf.capture_accumulated_frames_max;
    snapshot.cap_rects_coalesced_rate = perf.capture_frames > 0
        ? static_cast<double>(perf.capture_rects_coalesced) / static_cast<double>(perf.capture_frames)
        : 0.0;
    snapshot.infer_fps = elapsed > 0.0 ? static_cast<double>(perf.infer_frames) / elapsed : 0.0;
    snapshot.infer_loop_ms = perf.infer_frames > 0 ? (perf.infer_loop_s * 1000.0 / static_cast<double>(perf.infer_frames)) : 0.0;
    snapshot.infer_age_ms = perf.infer_frames > 0 ? (perf.infer_frame_age_s * 1000.0 / static_cast<double>(perf.infer_frames)) : 0.0;
    snapshot.infer_age_max_ms = perf.infer_frame_age_max_s * 1000.0;
    snapshot.infer_found = perf.infer_found;
    snapshot.infer_stale = perf.infer_stale;
    snapshot.infer_lock_rate = perf.infer_frames > 0 ? static_cast<double>(perf.infer_found) / static_cast<double>(perf.infer_frames) : 0.0;
    snapshot.infer_select_ms = perf.infer_frames > 0 ? (perf.infer_select_s * 1000.0 / static_cast<double>(perf.infer_frames)) : 0.0;
    snapshot.infer_tracker_update_ms = perf.infer_frames > 0 ? (perf.infer_tracker_update_s * 1000.0 / static_cast<double>(perf.infer_frames)) : 0.0;
    snapshot.infer_aim_predict_ms = perf.infer_frames > 0 ? (perf.infer_aim_predict_s * 1000.0 / static_cast<double>(perf.infer_frames)) : 0.0;
    snapshot.infer_aim_pid_ms = perf.infer_frames > 0 ? (perf.infer_aim_pid_s * 1000.0 / static_cast<double>(perf.infer_frames)) : 0.0;
    snapshot.infer_aim_sync_ms = perf.infer_frames > 0 ? (perf.infer_aim_sync_s * 1000.0 / static_cast<double>(perf.infer_frames)) : 0.0;
    snapshot.infer_preview_ms = perf.infer_frames > 0 ? (perf.infer_preview_s * 1000.0 / static_cast<double>(perf.infer_frames)) : 0.0;
    snapshot.infer_queue_ms = perf.infer_frames > 0 ? (perf.infer_queue_s * 1000.0 / static_cast<double>(perf.infer_frames)) : 0.0;
    snapshot.infer_backend_samples = perf.infer_backend_samples;
    snapshot.infer_backend_pre_ms = perf.infer_backend_samples > 0 ? (perf.infer_backend_pre_s * 1000.0 / static_cast<double>(perf.infer_backend_samples)) : 0.0;
    snapshot.infer_backend_exec_ms = perf.infer_backend_samples > 0 ? (perf.infer_backend_exec_s * 1000.0 / static_cast<double>(perf.infer_backend_samples)) : 0.0;
    snapshot.infer_backend_post_ms = perf.infer_backend_samples > 0 ? (perf.infer_backend_post_s * 1000.0 / static_cast<double>(perf.infer_backend_samples)) : 0.0;
    snapshot.infer_cmd_ms = perf.infer_cmd_samples > 0 ? (perf.infer_cmd_latency_s * 1000.0 / static_cast<double>(perf.infer_cmd_samples)) : 0.0;
    snapshot.kalman_residual_px = perf.kalman_samples > 0 ? (perf.kalman_residual_px / static_cast<double>(perf.kalman_samples)) : 0.0;
    snapshot.kalman_max_residual_px = perf.kalman_max_residual_px;
    snapshot.kalman_prediction_age_ms = perf.kalman_samples > 0 ? (perf.kalman_prediction_age_s * 1000.0 / static_cast<double>(perf.kalman_samples)) : 0.0;
    snapshot.kalman_predicted_only = perf.kalman_predicted_only;
    snapshot.kalman_snap = perf.kalman_snap;
    snapshot.control_send_hz = elapsed > 0.0 ? static_cast<double>(perf.control_sent) / elapsed : 0.0;
    snapshot.control_fresh_hz = elapsed > 0.0 ? static_cast<double>(perf.control_fresh_sent) / elapsed : 0.0;
    snapshot.control_servo_hz = elapsed > 0.0 ? static_cast<double>(perf.control_servo_sent) / elapsed : 0.0;
    snapshot.control_send_ms = perf.control_sent > 0 ? (perf.control_send_s * 1000.0 / static_cast<double>(perf.control_sent)) : 0.0;
    snapshot.control_cmd_age_ms = perf.control_sent > 0 ? (perf.control_cmd_age_s * 1000.0 / static_cast<double>(perf.control_sent)) : 0.0;
    snapshot.control_total_latency_ms = perf.control_latency_samples > 0 ? (perf.control_total_latency_s * 1000.0 / static_cast<double>(perf.control_latency_samples)) : 0.0;
    snapshot.control_total_latency_full_ms = perf.control_latency_full_samples > 0 ? (perf.control_total_latency_full_s * 1000.0 / static_cast<double>(perf.control_latency_full_samples)) : 0.0;
    snapshot.control_total_apply_latency_ms = perf.control_apply_latency_samples > 0 ? (perf.control_total_apply_latency_s * 1000.0 / static_cast<double>(perf.control_apply_latency_samples)) : 0.0;
    snapshot.control_total_apply_latency_full_ms = perf.control_apply_latency_full_samples > 0 ? (perf.control_total_apply_latency_full_s * 1000.0 / static_cast<double>(perf.control_apply_latency_full_samples)) : 0.0;
    snapshot.control_fresh_latency_ms = perf.control_fresh_latency_samples > 0 ? (perf.control_fresh_latency_s * 1000.0 / static_cast<double>(perf.control_fresh_latency_samples)) : 0.0;
    snapshot.control_fresh_latency_full_ms = perf.control_fresh_latency_full_samples > 0 ? (perf.control_fresh_latency_full_s * 1000.0 / static_cast<double>(perf.control_fresh_latency_full_samples)) : 0.0;
    snapshot.control_fresh_apply_latency_ms = perf.control_fresh_apply_latency_samples > 0 ? (perf.control_fresh_apply_latency_s * 1000.0 / static_cast<double>(perf.control_fresh_apply_latency_samples)) : 0.0;
    snapshot.control_fresh_apply_latency_full_ms = perf.control_fresh_apply_latency_full_samples > 0 ? (perf.control_fresh_apply_latency_full_s * 1000.0 / static_cast<double>(perf.control_fresh_apply_latency_full_samples)) : 0.0;
    snapshot.control_servo_latency_ms = perf.control_servo_latency_samples > 0 ? (perf.control_servo_latency_s * 1000.0 / static_cast<double>(perf.control_servo_latency_samples)) : 0.0;
    snapshot.control_servo_latency_full_ms = perf.control_servo_latency_full_samples > 0 ? (perf.control_servo_latency_full_s * 1000.0 / static_cast<double>(perf.control_servo_latency_full_samples)) : 0.0;
    snapshot.control_servo_apply_latency_ms = perf.control_servo_apply_latency_samples > 0 ? (perf.control_servo_apply_latency_s * 1000.0 / static_cast<double>(perf.control_servo_apply_latency_samples)) : 0.0;
    snapshot.control_servo_apply_latency_full_ms = perf.control_servo_apply_latency_full_samples > 0 ? (perf.control_servo_apply_latency_full_s * 1000.0 / static_cast<double>(perf.control_servo_apply_latency_full_samples)) : 0.0;
    snapshot.control_aim_due_hz = elapsed > 0.0 ? static_cast<double>(perf.control_aim_due) / elapsed : 0.0;
    snapshot.control_aim_fresh_budget_hz = elapsed > 0.0 ? static_cast<double>(perf.control_aim_fresh_budget) / elapsed : 0.0;
    snapshot.control_aim_servo_budget_hz = elapsed > 0.0 ? static_cast<double>(perf.control_aim_servo_budget) / elapsed : 0.0;
    snapshot.control_aim_fresh_deferred_hz = elapsed > 0.0 ? static_cast<double>(perf.control_aim_fresh_deferred) / elapsed : 0.0;
    snapshot.control_aim_zero_hz = elapsed > 0.0 ? static_cast<double>(perf.control_aim_zero) / elapsed : 0.0;
    snapshot.control_servo_zero_hz = elapsed > 0.0 ? static_cast<double>(perf.control_servo_zero) / elapsed : 0.0;
    snapshot.control_stale_drop = perf.control_stale_drop;
    snapshot.control_mode_drop = perf.control_mode_drop;

    perf.reset(now);
    return snapshot;
}

bool isInlineGpuCaptureSchedule(const GpuCaptureSchedule schedule) {
    return schedule == GpuCaptureSchedule::Inline || schedule == GpuCaptureSchedule::InlineTensorRt;
}

bool isFreshOnlyCaptureEnabled(const GpuCaptureSchedule schedule, const RuntimeConfig& runtime) {
    switch (schedule) {
    case GpuCaptureSchedule::AsyncLatest:
    case GpuCaptureSchedule::Inline:
        return runtime.async_gpu_capture_fresh_only_enable;
    case GpuCaptureSchedule::InlineTensorRt:
        return runtime.tensorrt_inline_fresh_only_enable;
    case GpuCaptureSchedule::None:
    default:
        return false;
    }
}

double effectiveDisplayRateServoHz(const RuntimeConfig& runtime, const double detected_refresh_hz) {
    double requested_hz = runtime.display_rate_servo_hz > 0.0
        ? runtime.display_rate_servo_hz
        : detected_refresh_hz;
    if (requested_hz <= 0.0) {
        requested_hz = 240.0;
    }
    return clamp(requested_hz, 1.0, 1000.0);
}

}  // namespace

DeltaApp::DeltaApp(StaticConfig config, RuntimeConfig runtime)
    : config_(std::move(config)),
      runtime_store_(std::move(runtime)),
      capture_(makeDefaultCaptureSource(config_)),
      inference_(makeInferenceEngine(config_)),
      input_sender_(makeInputSender()),
      mouse_move_suppressor_(makeMouseMoveSuppressor()),
      recoil_scheduler_(std::make_unique<RecoilScheduler>(config_)),
      debug_preview_(makeDebugPreviewWindow(config_)),
      debug_overlay_(makeDebugOverlayWindow(config_)),
      frontend_(makeRuntimeFrontend(config_, runtime_store_, shared_)),
      perf_(std::make_unique<RuntimePerfWindow>()) {
    const GpuCaptureSchedule capture_schedule = inference_ ? inference_->gpuCaptureSchedule() : GpuCaptureSchedule::None;
    if (capture_ && inference_ && isInlineGpuCaptureSchedule(capture_schedule)) {
        capture_->setGpuConsumerStream(inference_->gpuInputStream());
    }
    if (capture_) {
        capture_->setCachedFrameTimeoutMs(runtime_store_.snapshot().capture_cached_timeout_ms);
    }
    initializeSharedState();
}

DeltaApp::DeltaApp(StaticConfig config, RuntimeConfig runtime, ReplayOnly)
    : config_(std::move(config)), runtime_store_(std::move(runtime)),
      recoil_scheduler_(std::make_unique<RecoilScheduler>(config_)) {
    initializeSharedState();
}

void DeltaApp::replay(StaticConfig config, RuntimeConfig runtime, ITrackingReplay& source) {
    DeltaApp app(std::move(config), std::move(runtime), ReplayOnly{});
    app.inferenceLoop(&source);
}

void DeltaApp::initializeSharedState() {
    const auto center = screenCenter(config_);
    const RuntimeConfig initial_runtime = runtime_store_.snapshot();
    std::lock_guard<std::mutex> lock(shared_.mutex);
    shared_.last_target_full = center;
    shared_.capture_focus_full = center;
    shared_.adaptive_capture_crop_size = initialEffectiveCaptureCropSize(config_, initial_runtime, false);
    shared_.adaptive_capture_crop_active = isAdaptiveCaptureCropActive(initial_runtime, false);
    shared_.tracking_strategy = trackingStrategyName(initial_runtime.tracking_strategy);
    shared_.detection_dampening_ready = !initial_runtime.detection_dampening_enable;
    shared_.detection_dampening_streak = 0;
    shared_.detection_dampening_required_frames = std::max(1, initial_runtime.detection_dampening_stable_frames);
    shared_.mouse_output_method = mouseOutputMethodName(initial_runtime.mouse_output_method);
    shared_.mouse_output_status = initial_runtime.mouse_output_method == MouseOutputMethod::Serial ? "disconnected" : "ready";
    shared_.serial_mouse_connected = false;
    shared_.serial_mouse_error.clear();
    shared_.recoil.mode = initial_runtime.recoil_mode;
    shared_.recoil.selected_profile_id = initial_runtime.selected_recoil_profile_id;
}

DeltaApp::~DeltaApp() = default;

int DeltaApp::run() {
    std::cout << "Delta native scaffold initialized.\n";
    std::cout << "Capture module: " << (capture_ ? capture_->name() : "none") << "\n";
    std::cout << "Inference module: " << (inference_ ? inference_->name() : "none") << "\n";
    std::cout << "Control module: " << (input_sender_ ? input_sender_->name() : "none") << "\n";
    if (!capture_ || !inference_ || !input_sender_) {
        std::cerr << "[fatal] Native runtime is missing a required module.\n";
        return 1;
    }
    if (config_.onnx_require_gpu && !inference_->gpuExecutionEnabled()) {
        std::cerr << "[fatal] GPU inference is required but no working GPU session was created.\n";
        return 1;
    }

    inference_->setModelConfidence(runtime_store_.snapshot().model_conf);
    inference_->warmup();
    std::cout << "Runtime ready. Open the frontend and press Insert to exit.\n";

    try {
        if (mouse_move_suppressor_) {
            mouse_move_suppressor_->setDebugLogging(runtime_store_.snapshot().mouse_move_suppress_on_fire_debug);
            mouse_move_suppressor_->start();
            const MouseMoveSuppressionStatus status = mouse_move_suppressor_->snapshot();
            std::lock_guard<std::mutex> lock(shared_.mutex);
            shared_.mouse_move_suppress_supported = status.supported;
            shared_.mouse_move_suppress_active = status.active;
            shared_.mouse_move_suppress_count = status.suppressed_count;
        }
        if (frontend_) {
            frontend_->start();
        }
        if (debug_preview_) {
            debug_preview_->start();
            debug_preview_->setEnabled(runtime_store_.snapshot().debug_preview_enable);
        }
        if (debug_overlay_) {
            debug_overlay_->start();
            debug_overlay_->setEnabled(runtime_store_.snapshot().debug_overlay_enable);
        }
        if (config_.perf_log_enable && perf_) {
            perf_thread_ = AppThread([this]() { perfLoop(); });
        }
        const GpuCaptureSchedule capture_schedule = inference_ ? inference_->gpuCaptureSchedule() : GpuCaptureSchedule::None;
        if (!isInlineGpuCaptureSchedule(capture_schedule)) {
            capture_thread_ = AppThread([this]() { captureLoop(); });
        }
        inference_thread_ = AppThread([this]() { inferenceLoop(); });
        recoil_thread_ = AppThread([this]() { recoilLoop(); });
        control_thread_ = AppThread([this]() { controlLoop(); });
        side_button_key_sequence_thread_ = AppThread([this]() { sideButtonKeySequenceLoop(); });

        while (true) {
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                if (!shared_.running) {
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    } catch (...) {
        stop();
        if (mouse_move_suppressor_) {
            mouse_move_suppressor_->stop();
        }
        if (debug_preview_) {
            debug_preview_->stop();
        }
        if (debug_overlay_) {
            debug_overlay_->stop();
        }
        if (frontend_) {
            frontend_->stop();
        }
        throw;
    }

    stop();
    if (inference_thread_.joinable()) {
        inference_thread_.join();
    }
    if (capture_thread_.joinable()) {
        capture_thread_.join();
    }
    gpu_frame_slot_.clear();
    frame_slot_.clear();
    if (capture_) {
        capture_->close();
    }
    if (control_thread_.joinable()) {
        control_thread_.join();
    }
    if (recoil_thread_.joinable()) {
        recoil_thread_.join();
    }
    if (side_button_key_sequence_thread_.joinable()) {
        side_button_key_sequence_thread_.join();
    }
    if (perf_thread_.joinable()) {
        perf_thread_.join();
    }
    if (mouse_move_suppressor_) {
        mouse_move_suppressor_->stop();
    }
    if (debug_preview_) {
        debug_preview_->stop();
    }
    if (debug_overlay_) {
        debug_overlay_->stop();
    }
    if (frontend_) {
        frontend_->stop();
    }

    return 0;
}

void DeltaApp::stop() {
    {
        std::lock_guard<std::mutex> lock(shared_.mutex);
        shared_.running = false;
    }
    if (mouse_move_suppressor_) {
        mouse_move_suppressor_->setSuppressionActive(false);
        const MouseMoveSuppressionStatus status = mouse_move_suppressor_->snapshot();
        std::lock_guard<std::mutex> lock(shared_.mutex);
        shared_.mouse_move_suppress_supported = status.supported;
        shared_.mouse_move_suppress_active = status.active;
        shared_.mouse_move_suppress_count = status.suppressed_count;
    }
}

void DeltaApp::captureLoop() {
    try {
        const auto center = screenCenter(config_);
        const GpuCaptureSchedule capture_schedule = inference_ ? inference_->gpuCaptureSchedule() : GpuCaptureSchedule::None;
        const bool prefer_gpu = capture_schedule == GpuCaptureSchedule::AsyncLatest;

        for (;;) {
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                if (!shared_.running) {
                    break;
                }
            }

            const RuntimeConfig runtime = runtime_store_.snapshot();
            const bool freeze_capture_to_center = runtime.capture_freeze_to_center_enable;
            const bool skip_cached_async_gpu =
                prefer_gpu && isFreshOnlyCaptureEnabled(capture_schedule, runtime);
            if (capture_) {
                capture_->setFreshOnly(skip_cached_async_gpu);
            }
            std::pair<int, int> focus = center;
            int shared_crop_size = 0;
            bool right_pressed = false;
            bool shared_adaptive_crop_active = false;
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                focus = selectCaptureFocus(
                    freeze_capture_to_center,
                    shared_.target_found,
                    center,
                    shared_.capture_focus_full);
                right_pressed = shared_.toggles.right_pressed;
                shared_adaptive_crop_active = shared_.adaptive_capture_crop_active;
                if (shared_.adaptive_capture_crop_size > 0) {
                    shared_crop_size = shared_.adaptive_capture_crop_size;
                }
            }
            focus = applyThirdPersonCaptureOffset(
                focus,
                effectiveThirdPersonCaptureOffset(runtime, right_pressed),
                config_.screen_w,
                config_.screen_h);
            int crop_size = initialEffectiveCaptureCropSize(config_, runtime, right_pressed);
            if (isAdaptiveCaptureCropActive(runtime, right_pressed) && shared_adaptive_crop_active && shared_crop_size > 0) {
                crop_size = shared_crop_size;
            }

            const CaptureRegion region = buildCaptureRegion(config_, focus.first, focus.second, crop_size);
            bool captured = false;

            if (prefer_gpu) {
                const auto grab_start = SteadyClock::now();
                if (std::optional<GpuFramePacket> packet = capture_->grabGpu(region); packet.has_value()) {
                    const CaptureTimings timings = packet->timings;
                    if (timings.output_refresh_hz > 0.0) {
                        std::lock_guard<std::mutex> lock(shared_.mutex);
                        shared_.display_refresh_hz = timings.output_refresh_hz;
                    }
                    if (skip_cached_async_gpu && timings.used_cached_frame) {
                        if (perf_) {
                            recordCaptureCachedSkip(*perf_);
                        }
                        continue;
                    }
                    frame_slot_.clear();
                    gpu_frame_slot_.put(std::move(*packet));
                    if (perf_) {
                        recordCapturePerf(*perf_, secondsSince(grab_start, SteadyClock::now()), false, timings);
                    }
                    captured = true;
                } else if (perf_) {
                    recordCapturePerf(*perf_, secondsSince(grab_start, SteadyClock::now()), true);
                }
            }

            const bool gpu_capture_unavailable = prefer_gpu && capture_ && !capture_->supportsGpuCapture();
            if (!captured && (!prefer_gpu || gpu_capture_unavailable)) {
                const auto grab_start = SteadyClock::now();
                if (std::optional<FramePacket> packet = capture_->grab(region); packet.has_value()) {
                    gpu_frame_slot_.clear();
                    const CaptureTimings timings = packet->timings;
                    if (timings.output_refresh_hz > 0.0) {
                        std::lock_guard<std::mutex> lock(shared_.mutex);
                        shared_.display_refresh_hz = timings.output_refresh_hz;
                    }
                    frame_slot_.put(std::move(*packet));
                    if (perf_) {
                        recordCapturePerf(*perf_, secondsSince(grab_start, SteadyClock::now()), false, timings);
                    }
                    captured = true;
                } else if (perf_) {
                    recordCapturePerf(*perf_, secondsSince(grab_start, SteadyClock::now()), true);
                }
            }

            if (!captured) {
                std::this_thread::sleep_for(kCaptureIdleSleep);
            }
        }
    } catch (const std::exception& ex) {
        std::cerr << "[capture] loop failed: " << ex.what() << "\n";
        stop();
    }

}

void DeltaApp::inferenceLoop(ITrackingReplay* replay) {
    try {
        std::optional<ReplayFrame> replay_frame;
        ReplayResult replay_result;
        InferenceAppTimings app_timings{};
        SteadyClock::time_point replay_wall_start{};
        SteadyClock::time_point previous_replay_tick{};
        SteadyClock::time_point previous_delivery_tick{};
        const auto steadyNow = [&]() { return replay_frame ? replay_frame->now : SteadyClock::now(); };
        const auto systemNow = [&]() {
            return replay_frame
                ? SystemClock::time_point(std::chrono::duration_cast<SystemClock::duration>(replay_frame->now.time_since_epoch()))
                : SystemClock::now();
        };
        const auto center = screenCenter(config_);
        PIDController pid_x{};
        PIDController pid_y{};
        LegacyPidAxisState legacy_pid_x{};
        LegacyPidAxisState legacy_pid_y{};
        PredictivePidController predictive_pid{};
        CalibratedController calibrated_controller{};
        const std::uint64_t reference_seed = replay ? replay->randomSeed()
            : static_cast<std::uint64_t>(SteadyClock::now().time_since_epoch().count());
        SigmaDriftShaper sigma_drift{};

        RuntimeConfig runtime = runtime_store_.snapshot();
        const auto configurePidControllers = [&](const RuntimeConfig& current) {
            pid_x.configure(
                current.kp,
                current.ki,
                current.kd,
                current.integral_limit,
                current.anti_windup_gain,
                current.derivative_alpha,
                current.output_limit);
            pid_y.configure(
                current.kp,
                current.ki,
                current.kd,
                current.integral_limit,
                current.anti_windup_gain,
                current.derivative_alpha,
                current.output_limit);
            predictive_pid.configure(buildPredictivePidConfig(current));
            auto sigma_config = buildSigmaDriftConfig(current);
            if (replay) sigma_config.random_seed = std::max<std::uint64_t>(1, replay->randomSeed());
            sigma_drift.configure(sigma_config);
        };
        configurePidControllers(runtime);
        if (capture_) {
            capture_->setCachedFrameTimeoutMs(runtime.capture_cached_timeout_ms);
        }

        RuntimeConfig last_pid_runtime = runtime;
        double last_capture_cached_timeout_ms = runtime.capture_cached_timeout_ms;
        std::uint64_t last_reset_token = runtime_store_.resetToken();
        RuntimeConfig last_tracker_runtime = runtime;
        RuntimeConfig last_detection_dampening_runtime = runtime;
        TrackingStrategy last_tracking_strategy = runtime.tracking_strategy;
        AimMode last_aim_mode = runtime.aim_mode;
        auto tracker = makeTargetTracker(
            last_tracking_strategy,
            trackerVelocityAlpha(runtime),
            runtime.kalman_prediction_enable,
            runtime.kalman_process_noise,
            runtime.kalman_measurement_noise);
        TargetAssociationTracker target_association{};
        target_association.configure(buildTargetAssociationConfig(runtime));
        TargetGuardState target_guard_state{};
        TargetLeadState target_lead_state{};
        DetectionDampeningState detection_dampening_state{};
        PIDSettleState pid_settle_state{};
        int lost_frames = 0;
        int active_target_cls = -1;
        float last_box_w = 0.0F;
        float last_box_h = 0.0F;
        std::optional<std::array<int, 4>> last_target_bbox;
        SteadyClock::time_point last_pid_tick{};
        SteadyClock::time_point last_track_tick{};
        SteadyClock::time_point last_source_tick{};
        std::uint64_t last_source_id=0;
        SteadyClock::time_point last_measurement_tick{};
        std::uint64_t last_kalman_snap_count = 0;
        bool last_debug_preview_enabled = runtime.debug_preview_enable;
        bool last_debug_overlay_enabled = runtime.debug_overlay_enable;
        bool preview_idle_state = true;
        std::optional<ThirdPersonCaptureOffset> last_effective_capture_offset;
        std::optional<bool> last_effective_adaptive_capture_crop;
        const auto resetPidControllers = [&](const SteadyClock::time_point pid_tick = SteadyClock::time_point{}) {
            pid_x.reset();
            pid_y.reset();
            legacy_pid_x.reset();
            legacy_pid_y.reset();
            predictive_pid.reset();
            calibrated_controller.reset();
            sigma_drift.reset();
            pid_settle_state.reset();
            last_pid_tick = pid_tick;
        };

        {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            shared_.tracking_strategy = trackingStrategyName(last_tracking_strategy);
        }
        if (debug_preview_) {
            debug_preview_->setEnabled(last_debug_preview_enabled);
        }
        if (debug_overlay_) {
            debug_overlay_->setEnabled(last_debug_overlay_enabled);
        }

        for (;;) {
            if (replay) {
                if (replay_frame) {
                    replay_result.processing_us = std::chrono::duration<double, std::micro>(SteadyClock::now() - replay_wall_start).count();
                    replay_result.command = command_slot_.try_take();
                    {
                        std::lock_guard<std::mutex> lock(shared_.mutex);
                        replay_result.servo = shared_.display_rate_servo;
                        replay_result.recoil = shared_.recoil;
                        replay_result.dispatch_feedback = {
                            shared_.cmd_send_latency_ema_s.load(std::memory_order_relaxed),
                            shared_.ctrl_sent_vx_ema.load(std::memory_order_relaxed),
                            shared_.ctrl_sent_vy_ema.load(std::memory_order_relaxed)};
                    }
                    if (tracker->initialized()) replay_result.track = tracker->state();
                    replay_result.tracker_diagnostics = tracker->diagnostics();
                    replay_result.lost_frames = lost_frames;
                    replay_result.output_ready = shared_.detection_dampening_ready;
                    replay_result.association_id = target_association.diagnostics().active_id;
                    replay_result.next_crop_size = shared_.adaptive_capture_crop_size;
                    replay_result.selection_us = app_timings.select_s * 1e6;
                    replay_result.tracking_us = app_timings.tracker_update_s * 1e6;
                    replay_result.prediction_us = app_timings.aim_predict_s * 1e6;
                    replay_result.control_us = app_timings.aim_pid_s * 1e6;
                    replay->observe(replay_result);
                }
                auto focus = selectCaptureFocus(runtime.capture_freeze_to_center_enable,
                    shared_.target_found, center, shared_.capture_focus_full);
                focus = applyThirdPersonCaptureOffset(focus,
                    effectiveThirdPersonCaptureOffset(runtime, shared_.toggles.right_pressed), config_.screen_w, config_.screen_h);
                int crop_size = initialEffectiveCaptureCropSize(config_, runtime, shared_.toggles.right_pressed);
                if (shared_.adaptive_capture_crop_active && shared_.adaptive_capture_crop_size > 0)
                    crop_size = shared_.adaptive_capture_crop_size;
                replay_frame = replay->next(buildCaptureRegion(config_, focus.first, focus.second, crop_size));
                if (!replay_frame) break;
                if (replay_frame->now <= previous_replay_tick
                    || replay_frame->frame.frame_ready <= SteadyClock::time_point{}
                    || replay_frame->frame.frame_ready > replay_frame->now
                    || replay_frame->frame.capture.width <= 0 || replay_frame->frame.capture.height <= 0) {
                    throw std::invalid_argument("Replay requires increasing positive time, a valid crop, and non-future positive observation timestamps");
                }
                for(const auto& delivery:replay_frame->dispatch_feedback) {
                    if(delivery.completed_at<=SteadyClock::time_point{}
                        || delivery.completed_at<previous_delivery_tick
                        || delivery.completed_at<previous_replay_tick
                        || delivery.completed_at>replay_frame->now
                        || delivery.command.cmd_generated>delivery.completed_at)
                        throw std::invalid_argument("Replay delivery feedback must be chronological and available before inference");
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    noteCommandDeliveryLocked(shared_,delivery);
                    previous_delivery_tick=delivery.completed_at;
                }
                previous_replay_tick = replay_frame->now;
                shared_.toggles = replay_frame->toggles;
                // Controlled-time equivalent of recoilLoop; no output device is
                // constructed by replay. Run the production profile scheduler.
                const auto recoil_update = recoil_scheduler_->tick(runtime_store_.snapshot(),
                    shared_.toggles.recoil_tune_fallback, shared_.toggles.left_pressed,
                    shared_.toggles.x1_pressed, replay_frame->now);
                shared_.recoil = recoil_update.state;
                if (recoil_update.clear_pending) {
                    shared_.pending_recoil = {};
                }
                shared_.pending_recoil.dx += recoil_update.delta.dx;
                shared_.pending_recoil.dy += recoil_update.delta.dy;
                replay_result = {};
                replay_result.preview.capture_region = replay_frame->frame.capture;
                replay_result.preview.screen_center = center;
                app_timings = {};
                command_slot_.clear();
                replay_wall_start = SteadyClock::now();
            }
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                if (!shared_.running) {
                    break;
                }
            }
            const auto loop_start = SteadyClock::now();

            runtime = runtime_store_.snapshot();
            const std::uint64_t reset_token = runtime_store_.resetToken();
            if (inference_) inference_->setModelConfidence(runtime.model_conf);
            const bool tracking_enabled = runtime.tracking_enabled;
            const TargetAssociationConfig target_association_config = buildTargetAssociationConfig(runtime);
            const TargetGuardConfig target_guard_config = buildTargetGuardConfig(runtime);
            const TargetLeadConfig target_lead_config = buildTargetLeadConfig(runtime);
            const DetectionDampeningConfig detection_dampening_config = buildDetectionDampeningConfig(runtime);
            const TriggerbotConfig triggerbot_config = buildTriggerbotConfig(runtime);
            const bool debug_preview_enabled = runtime.debug_preview_enable;
            const bool debug_overlay_enabled = runtime.debug_overlay_enable;
            const bool debug_visuals_enabled = replay || debug_preview_enabled || debug_overlay_enabled;
            const auto publishDebugSnapshot = [&](DebugPreviewSnapshot snapshot) {
                if (replay) replay_result.preview = snapshot;
                if (debug_preview_ && debug_preview_enabled) {
                    debug_preview_->publish(snapshot);
                }
                if (debug_overlay_ && debug_overlay_enabled) {
                    debug_overlay_->publish(std::move(snapshot));
                }
            };
            const auto makeInactiveCaptureRegion = [&](const bool right_pressed, const int crop_size) {
                const std::pair<int, int> focus = applyThirdPersonCaptureOffset(
                    center,
                    effectiveThirdPersonCaptureOffset(runtime, right_pressed),
                    config_.screen_w,
                    config_.screen_h);
                return buildCaptureRegion(config_, focus.first, focus.second, crop_size);
            };
            const auto clearAimStateWithEffectiveCrop = [&]() -> std::pair<int, bool> {
                int reset_crop_size = initialEffectiveCaptureCropSize(config_, runtime, false);
                bool right_pressed = false;
                {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    right_pressed = shared_.toggles.right_pressed;
                    reset_crop_size = initialEffectiveCaptureCropSize(config_, runtime, right_pressed);
                    clearAimStateLocked(
                        shared_,
                        center,
                        runtime.tracking_strategy,
                        reset_crop_size,
                        isAdaptiveCaptureCropActive(runtime, right_pressed),
                        runtime);
                }
                return {reset_crop_size, right_pressed};
            };

            if (debug_preview_ && debug_preview_enabled != last_debug_preview_enabled) {
                debug_preview_->setEnabled(debug_preview_enabled);
                last_debug_preview_enabled = debug_preview_enabled;
                preview_idle_state = true;
            }
            if (debug_overlay_ && debug_overlay_enabled != last_debug_overlay_enabled) {
                debug_overlay_->setEnabled(debug_overlay_enabled);
                last_debug_overlay_enabled = debug_overlay_enabled;
                preview_idle_state = true;
            }

            if (capture_ && runtime.capture_cached_timeout_ms != last_capture_cached_timeout_ms) {
                capture_->setCachedFrameTimeoutMs(runtime.capture_cached_timeout_ms);
                last_capture_cached_timeout_ms = runtime.capture_cached_timeout_ms;
            }

            if (pidRuntimeSettingsChanged(runtime, last_pid_runtime)) {
                configurePidControllers(runtime);
                resetPidControllers();
                last_pid_runtime = runtime;
            }

            if (detectionDampeningRuntimeSettingsChanged(runtime, last_detection_dampening_runtime)) {
                detection_dampening_state.reset();
                command_slot_.clear();
                {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    shared_.detection_dampening_ready = !detection_dampening_config.enable;
                    shared_.detection_dampening_streak = 0;
                    shared_.detection_dampening_required_frames = detection_dampening_config.stable_frames;
                    shared_.display_rate_servo = {};
                }
                last_detection_dampening_runtime = runtime;
            }

            if (reset_token != last_reset_token) {
                resetPidControllers();
                tracker->reset();
                target_association.reset();
                last_kalman_snap_count = 0;
                target_guard_state.reset();
                target_lead_state.reset();
                detection_dampening_state.reset();
                last_reset_token = reset_token;
            }

            if (!target_guard_config.enable) {
                target_guard_state.reset();
            }
            if (!target_lead_config.enable) {
                target_lead_state.reset();
            }

            tracker->configure(
                trackerVelocityAlpha(runtime),
                runtime.kalman_process_noise,
                runtime.kalman_measurement_noise);
            target_association.configure(target_association_config);
            if (trackerRuntimeSettingsChanged(runtime, last_tracker_runtime)) {
                tracker = makeTargetTracker(
                    runtime.tracking_strategy,
                    trackerVelocityAlpha(runtime),
                    runtime.kalman_prediction_enable,
                    runtime.kalman_process_noise,
                    runtime.kalman_measurement_noise);
                resetPidControllers();
                resetAimTrackingState(
                    lost_frames,
                    active_target_cls,
                    last_box_w,
                    last_box_h,
                    last_target_bbox,
                    last_pid_tick,
                    last_track_tick);
                target_guard_state.reset();
                target_association.reset();
                target_lead_state.reset();
                detection_dampening_state.reset();
                command_slot_.clear();
                last_kalman_snap_count = 0;
                const auto [reset_crop_size, reset_right_pressed] = clearAimStateWithEffectiveCrop();
                last_tracking_strategy = runtime.tracking_strategy;
                last_tracker_runtime = runtime;
                if (debug_visuals_enabled) {
                    publishDebugSnapshot(makeInactiveDebugPreviewSnapshot(
                        makeInactiveCaptureRegion(reset_right_pressed, reset_crop_size),
                        center));
                }
                preview_idle_state = true;
                std::this_thread::sleep_for(kInferenceIdleSleep);
                continue;
            }

            if (runtime.aim_mode != last_aim_mode) {
                tracker->reset();
                resetPidControllers();
                resetAimTrackingState(
                    lost_frames,
                    active_target_cls,
                    last_box_w,
                    last_box_h,
                    last_target_bbox,
                    last_pid_tick,
                    last_track_tick);
                target_guard_state.reset();
                target_association.reset();
                target_lead_state.reset();
                detection_dampening_state.reset();
                command_slot_.clear();
                const auto [reset_crop_size, reset_right_pressed] = clearAimStateWithEffectiveCrop();
                last_aim_mode = runtime.aim_mode;
                if (debug_visuals_enabled) {
                    publishDebugSnapshot(makeInactiveDebugPreviewSnapshot(
                        makeInactiveCaptureRegion(reset_right_pressed, reset_crop_size),
                        center));
                }
                preview_idle_state = true;
                std::this_thread::sleep_for(kInferenceIdleSleep);
                continue;
            }

            ToggleState toggles{};
            bool prev_target_found = false;
            int prev_target_cls = -1;
            std::pair<int, int> prev_target_full = center;
            SystemClock::time_point prev_target_time{};
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                toggles = shared_.toggles;
                prev_target_found = shared_.target_found;
                prev_target_cls = shared_.target_cls;
                prev_target_full = shared_.last_target_full;
                prev_target_time = shared_.target_time;
                shared_.tracking_strategy = trackingStrategyName(runtime.tracking_strategy);
            }

            const ThirdPersonCaptureOffset effective_capture_offset = effectiveThirdPersonCaptureOffset(
                runtime,
                toggles.right_pressed);
            const bool effective_adaptive_capture_crop = isAdaptiveCaptureCropActive(runtime, toggles.right_pressed);
            if (!last_effective_capture_offset.has_value() || !last_effective_adaptive_capture_crop.has_value()) {
                last_effective_capture_offset = effective_capture_offset;
                last_effective_adaptive_capture_crop = effective_adaptive_capture_crop;
            } else if (!sameThirdPersonCaptureOffset(*last_effective_capture_offset, effective_capture_offset)
                || *last_effective_adaptive_capture_crop != effective_adaptive_capture_crop) {
                tracker->reset();
                resetPidControllers();
                resetAimTrackingState(
                    lost_frames,
                    active_target_cls,
                    last_box_w,
                    last_box_h,
                    last_target_bbox,
                    last_pid_tick,
                    last_track_tick);
                target_guard_state.reset();
                target_association.reset();
                target_lead_state.reset();
                detection_dampening_state.reset();
                command_slot_.clear();
                const int reset_crop_size = initialEffectiveCaptureCropSize(config_, runtime, toggles.right_pressed);
                {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    clearAimStateLocked(
                        shared_,
                        center,
                        runtime.tracking_strategy,
                        reset_crop_size,
                        effective_adaptive_capture_crop,
                        runtime);
                }
                last_effective_capture_offset = effective_capture_offset;
                last_effective_adaptive_capture_crop = effective_adaptive_capture_crop;
                if (debug_visuals_enabled) {
                    const std::pair<int, int> preview_focus = applyThirdPersonCaptureOffset(
                        center,
                        effective_capture_offset,
                        config_.screen_w,
                        config_.screen_h);
                    publishDebugSnapshot(makeInactiveDebugPreviewSnapshot(
                        buildCaptureRegion(config_, preview_focus.first, preview_focus.second, reset_crop_size),
                        center));
                }
                preview_idle_state = true;
                std::this_thread::sleep_for(kInferenceIdleSleep);
                continue;
            }

            const bool engage_active = (toggles.mode != 0)
                && isLeftHoldEngageSatisfied(
                    toggles.left_hold_engage,
                    runtime.left_hold_engage_button,
                    toggles.left_pressed,
                    toggles.right_pressed,
                    toggles.x1_pressed);
            const bool triggerbot_monitor_active = isTriggerbotMonitorActive(
                triggerbot_config,
                toggles.mode != 0,
                toggles.left_pressed);
            const bool debug_overlay_observe_active = debug_overlay_enabled && !engage_active && !triggerbot_monitor_active;

            if (!(engage_active || triggerbot_monitor_active || debug_overlay_observe_active)) {
                tracker->reset();
                resetPidControllers();
                resetAimTrackingState(
                    lost_frames,
                    active_target_cls,
                    last_box_w,
                    last_box_h,
                    last_target_bbox,
                    last_pid_tick,
                    last_track_tick);
                target_guard_state.reset();
                target_association.reset();
                target_lead_state.reset();
                detection_dampening_state.reset();
                command_slot_.clear();
                const int reset_crop_size = initialEffectiveCaptureCropSize(config_, runtime, toggles.right_pressed);
                {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    clearAimStateLocked(
                        shared_,
                        center,
                        runtime.tracking_strategy,
                        reset_crop_size,
                        isAdaptiveCaptureCropActive(runtime, toggles.right_pressed),
                        runtime);
                }
                if (debug_visuals_enabled && !preview_idle_state) {
                    publishDebugSnapshot(makeInactiveDebugPreviewSnapshot(
                        makeInactiveCaptureRegion(toggles.right_pressed, reset_crop_size),
                        center));
                }
                preview_idle_state = true;
                std::this_thread::sleep_for(kInferenceIdleSleep);
                continue;
            }
            preview_idle_state = false;

            if (debug_overlay_observe_active) {
                tracker->reset();
                resetPidControllers();
                resetAimTrackingState(
                    lost_frames,
                    active_target_cls,
                    last_box_w,
                    last_box_h,
                    last_target_bbox,
                    last_pid_tick,
                    last_track_tick);
                target_guard_state.reset();
                target_association.reset();
                target_lead_state.reset();
                detection_dampening_state.reset();
                command_slot_.clear();
                const int reset_crop_size = initialEffectiveCaptureCropSize(config_, runtime, toggles.right_pressed);
                {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    clearAimStateLocked(
                        shared_,
                        center,
                        runtime.tracking_strategy,
                        reset_crop_size,
                        isAdaptiveCaptureCropActive(runtime, toggles.right_pressed),
                        runtime);
                }
            }

            app_timings = {};
            std::optional<FramePacket> cpu_packet;
            std::optional<GpuFramePacket> gpu_packet;
            const GpuCaptureSchedule capture_schedule = inference_ ? inference_->gpuCaptureSchedule() : GpuCaptureSchedule::None;
            if (replay_frame) {
                cpu_packet = replay_frame->frame;
            } else if (capture_schedule == GpuCaptureSchedule::AsyncLatest) {
                gpu_packet = gpu_frame_slot_.wait_take_for(kInferenceIdleSleep);
                if (!gpu_packet.has_value() && capture_ && !capture_->supportsGpuCapture()) {
                    cpu_packet = frame_slot_.try_take();
                }
            } else if (isInlineGpuCaptureSchedule(capture_schedule)) {
                std::pair<int, int> focus = center;
                int shared_crop_size = 0;
                bool right_pressed = false;
                bool shared_adaptive_crop_active = false;
                {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    focus = selectCaptureFocus(
                        runtime.capture_freeze_to_center_enable,
                        shared_.target_found,
                        center,
                        shared_.capture_focus_full);
                    right_pressed = shared_.toggles.right_pressed;
                    shared_adaptive_crop_active = shared_.adaptive_capture_crop_active;
                    if (shared_.adaptive_capture_crop_size > 0) {
                        shared_crop_size = shared_.adaptive_capture_crop_size;
                    }
                }
                focus = applyThirdPersonCaptureOffset(
                    focus,
                    effectiveThirdPersonCaptureOffset(runtime, right_pressed),
                    config_.screen_w,
                    config_.screen_h);
                int crop_size = initialEffectiveCaptureCropSize(config_, runtime, right_pressed);
                if (isAdaptiveCaptureCropActive(runtime, right_pressed) && shared_adaptive_crop_active && shared_crop_size > 0) {
                    crop_size = shared_crop_size;
                }
                const CaptureRegion region = buildCaptureRegion(config_, focus.first, focus.second, crop_size);
                const auto grab_start = SteadyClock::now();
                if (capture_) {
                    capture_->setFreshOnly(isFreshOnlyCaptureEnabled(capture_schedule, runtime));
                }
                gpu_packet = capture_->grabGpu(region);
                if (!gpu_packet.has_value()) {
                    cpu_packet = capture_->grab(region);
                }
                const CaptureTimings packet_capture_timings = gpu_packet.has_value()
                    ? gpu_packet->timings
                    : (cpu_packet.has_value() ? cpu_packet->timings : CaptureTimings{});
                if (packet_capture_timings.output_refresh_hz > 0.0) {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    shared_.display_refresh_hz = packet_capture_timings.output_refresh_hz;
                }
                const bool skip_cached_inline = isFreshOnlyCaptureEnabled(capture_schedule, runtime)
                    && (
                        (gpu_packet.has_value() && gpu_packet->timings.used_cached_frame)
                        || (cpu_packet.has_value() && cpu_packet->timings.used_cached_frame)
                    );
                if (skip_cached_inline) {
                    if (perf_) {
                        recordCaptureCachedSkip(*perf_);
                    }
                    continue;
                }
                if (perf_) {
                    const std::optional<CaptureTimings> capture_timings = gpu_packet.has_value()
                        ? std::optional<CaptureTimings>(gpu_packet->timings)
                        : (cpu_packet.has_value() ? std::optional<CaptureTimings>(cpu_packet->timings) : std::nullopt);
                    recordCapturePerf(
                        *perf_,
                        secondsSince(grab_start, SteadyClock::now()),
                        !(gpu_packet.has_value() || cpu_packet.has_value()),
                        capture_timings);
                }
            } else {
                cpu_packet = frame_slot_.try_take();
            }
            if (!gpu_packet.has_value() && !cpu_packet.has_value()) {
                if (capture_schedule != GpuCaptureSchedule::AsyncLatest) {
                    std::this_thread::sleep_for(kInferenceIdleSleep);
                }
                continue;
            }

            const CaptureRegion capture_region = gpu_packet.has_value() ? gpu_packet->capture : cpu_packet->capture;
            const SteadyClock::time_point frame_ready = gpu_packet.has_value() ? gpu_packet->frame_ready : cpu_packet->frame_ready;
            const auto source_id=gpu_packet ? gpu_packet->source_id : cpu_packet->source_id;
            const auto source_present=gpu_packet ? gpu_packet->source_present : cpu_packet->source_present;
            const SteadyClock::time_point frame_time = source_present != SteadyClock::time_point{} ? source_present : frame_ready != SteadyClock::time_point{}
                ? frame_ready
                : (gpu_packet.has_value() ? gpu_packet->frame_time : cpu_packet->frame_time);
            const SteadyClock::time_point capture_done = gpu_packet.has_value() ? gpu_packet->capture_done : cpu_packet->capture_done;
            const SteadyClock::time_point acquire_started = gpu_packet.has_value() ? gpu_packet->acquire_started : cpu_packet->acquire_started;
            const double frame_age = secondsSince(frame_time, steadyNow());
            if (frame_age < 0 || frame_age*1000.0 > runtime.command_max_observation_age_ms
                || (source_id!=0 && source_id==last_source_id) || frame_time<=last_source_tick) {
                if (replay) replay_result.stale_frame = true;
                if (perf_) {
                    recordInferencePerf(*perf_, frame_age, secondsSince(loop_start, SteadyClock::now()), true, false, app_timings, {}, std::nullopt);
                }
                continue;
            }
            last_source_id=source_id;last_source_tick=frame_time;

            const int requested_target_cls = aimModeTargetClass(runtime.aim_mode);

            InferenceResult inference_result{};
            if (replay_frame) {
                inference_result.detections = replay_frame->detections;
            } else if (gpu_packet.has_value()) {
                inference_result = inference_->predictGpu(*gpu_packet, requested_target_cls);
            } else if (cpu_packet.has_value()) {
                inference_result = inference_->predict(*cpu_packet, requested_target_cls);
            }

            std::vector<Detection> detections = inference_result.detections;
            if (secondsSince(frame_time,steadyNow())*1000.0 > runtime.command_max_observation_age_ms) {
                if (replay) replay_result.stale_frame=true;
                command_slot_.clear();
                continue;
            }
            for (auto& detection : detections) {
                detection.bbox[0] += capture_region.left;
                detection.bbox[1] += capture_region.top;
                detection.bbox[2] += capture_region.left;
                detection.bbox[3] += capture_region.top;
                detection = scaleDetectionBox(detection, runtime.detection_box_scale, capture_region);
                const auto [aim_x, aim_y] = detectionAimPoint(
                    detection,
                    runtime.body_y_ratio,
                    runtime.head_x_ratio,
                    runtime.head_y_ratio);
                detection.x = aim_x;
                detection.y = aim_y;
            }
            detections.erase(
                std::remove_if(
                    detections.begin(),
                    detections.end(),
                    [&](const Detection& detection) {
                        return detection.conf < runtime.detection_min_conf;
                    }),
                detections.end());
            const AimCandidatePool aim_pool = buildAimCandidatePool(
                detections,
                runtime.aim_mode,
                runtime.body_y_ratio,
                runtime.head_x_ratio,
                runtime.head_y_ratio);

            const auto select_start = SteadyClock::now();
            std::optional<std::pair<float, float>> locked_point;
            bool locked_point_from_guard = false;
            if (tracking_enabled && tracker->initialized()) {
                const TrackerState tracker_state = tracker->state();
                locked_point = std::make_pair(tracker_state.x, tracker_state.y);
            } else if (tracking_enabled
                && prev_target_found
                && canReusePreviousTarget(runtime.aim_mode, aim_pool.using_head_candidates, prev_target_cls)
                && prev_target_time != SystemClock::time_point{}
                && secondsSince(prev_target_time, systemNow()) <= kTargetTimeoutSeconds) {
                locked_point = std::make_pair(static_cast<float>(prev_target_full.first), static_cast<float>(prev_target_full.second));
            } else if (target_guard_config.enable
                && target_guard_state.active.active
                && target_guard_state.active.last_accepted_point.has_value()) {
                locked_point = target_guard_state.active.last_accepted_point;
                locked_point_from_guard = true;
            }

            std::pair<float, float> assoc_ref = locked_point.value_or(std::make_pair(
                static_cast<float>(center.first),
                static_cast<float>(center.second)));
            float assoc_limit = kTargetLockMaxJump;
            if (locked_point.has_value() && tracker->initialized()) {
                const TrackerState assoc_state = tracker->state();
                assoc_ref = {
                    assoc_state.x + (assoc_state.vx * kAssocPredictDt),
                    assoc_state.y + (assoc_state.vy * kAssocPredictDt),
                };
                assoc_limit += std::min(
                    kAssocMaxJumpPad,
                    std::sqrt((assoc_state.vx * assoc_state.vx) + (assoc_state.vy * assoc_state.vy)) * kAssocSpeedJumpGain);
            }

            const auto pickFromPool = [&](const AimCandidatePool& pool) -> std::optional<StickyTargetPick> {
                if (!locked_point.has_value()) {
                    return pickStickyTarget(
                        pool.candidates,
                        center.first,
                        center.second,
                        std::nullopt,
                        runtime.sticky_bias_px);
                }
                return pickAssociatedStickyTarget(
                    pool.candidates,
                    center.first,
                    center.second,
                    assoc_ref,
                    assoc_limit,
                    locked_point,
                    last_target_bbox,
                    runtime.sticky_bias_px);
            };

            std::optional<CaptureRegion> guard_region;
            std::optional<StickyTargetPick> sticky;
            TargetAssociationPick association_pick{};
            TargetGuardMissResult target_guard_miss = TargetGuardMissResult::Inactive;
            const bool guard_active = target_guard_config.enable && target_guard_state.active.active;
            const bool association_enabled = tracking_enabled && target_association_config.enable;
            if (association_enabled) {
                const SteadyClock::time_point association_tick = steadyNow();
                const float association_dt = clamp(
                    last_track_tick == SteadyClock::time_point{}
                        ? kMinTrackDt
                        : static_cast<float>(secondsSince(last_track_tick, association_tick)),
                    kMinTrackDt,
                    kMaxTrackDt);
                target_association.update(detections, runtime.aim_mode, association_dt);
            } else {
                target_association.reset();
            }
            if (guard_active) {
                guard_region = buildTargetGuardRegion(
                    target_guard_state,
                    target_guard_config,
                    capture_region,
                    tracker->initialized() ? std::optional<std::pair<float, float>>(assoc_ref) : std::nullopt);
            }

            const auto associationToSticky = [](const TargetAssociationPick& pick) -> std::optional<StickyTargetPick> {
                if (!pick.detection.has_value()) {
                    return std::nullopt;
                }
                StickyTargetPick out{};
                out.detection = pick.detection;
                out.switched = pick.switched;
                return out;
            };

            const auto pickWithAssociation = [&](const AimCandidatePool& pool) -> bool {
                if (!association_enabled) {
                    return false;
                }
                association_pick = target_association.pick(pool.candidates, center.first, center.second);
                sticky = associationToSticky(association_pick);
                return sticky.has_value() || association_pick.locked_missing;
            };

            const bool association_locked_before_pick = association_enabled && target_association.hasLockedTrack();
            if (association_enabled && association_locked_before_pick) {
                (void)pickWithAssociation(aim_pool);
            }
            if (!sticky.has_value() && !association_pick.locked_missing && guard_active) {
                const std::vector<Detection> guarded_detections = filterDetectionsInTargetGuard(detections, guard_region);
                const AimCandidatePool guarded_pool = buildAimCandidatePool(
                    guarded_detections,
                    runtime.aim_mode,
                    runtime.body_y_ratio,
                    runtime.head_x_ratio,
                    runtime.head_y_ratio);
                if (!pickWithAssociation(guarded_pool)) {
                    sticky = pickFromPool(guarded_pool);
                }
                if (!sticky.has_value() || !sticky->detection.has_value()) {
                    target_guard_miss = noteTargetGuardMiss(target_guard_state, target_guard_config);
                    if (target_guard_miss == TargetGuardMissResult::Expired) {
                        if (locked_point_from_guard) {
                            locked_point.reset();
                            assoc_ref = std::make_pair(static_cast<float>(center.first), static_cast<float>(center.second));
                            assoc_limit = kTargetLockMaxJump;
                        }
                        guard_region.reset();
                        if (!pickWithAssociation(aim_pool)) {
                            sticky = pickFromPool(aim_pool);
                        }
                    }
                }
            } else if (!sticky.has_value() && !association_pick.locked_missing) {
                if (!pickWithAssociation(aim_pool)) {
                    sticky = pickFromPool(aim_pool);
                }
            }

            const bool motion_stability = runtime.motion_stability_enable && runtime.detection_dampening_enable;
            MotionSelection motion_selection;
            if (motion_stability && !debug_overlay_observe_active) {
                std::pair<float,float> camera_displacement{};
                std::pair<float,float> camera_displacement_now{};
                const auto motion_now=steadyNow();
                if (calibratedControlActive(runtime) && detection_dampening_state.accepted_detection) {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    const auto history_start=calibratedHistoryTime(runtime,detection_dampening_state.last_observation);
                    if (const auto delivered=shared_.delivered_motion.between(history_start,calibratedHistoryTime(runtime,frame_time))) {
                        camera_displacement={float((*delivered)[0]*runtime.calibrated_pixels_per_count_x),
                            float((*delivered)[1]*runtime.calibrated_pixels_per_count_y)};
                    }
                    if (const auto delivered=shared_.delivered_motion.between(history_start,motion_now)) {
                        camera_displacement_now={float((*delivered)[0]*runtime.calibrated_pixels_per_count_x),
                            float((*delivered)[1]*runtime.calibrated_pixels_per_count_y)};
                    }
                }
                motion_selection = noteMotionSelection(detection_dampening_state, runtime,
                    sticky ? sticky->detection : std::nullopt, aim_pool.candidates, frame_time, motion_now,capture_region,
                    camera_displacement,camera_displacement_now);
                if (replay) {
                    replay_result.motion_ambiguous=motion_selection.ambiguous;
                    replay_result.motion_decision=motion_selection.decision;
                    replay_result.motion_residual_px=motion_selection.residual_px;
                    replay_result.motion_matches=motion_selection.matches;
                }
                if (motion_selection.detection) {
                    StickyTargetPick accepted{};
                    accepted.detection=motion_selection.detection;
                    accepted.switched=motion_selection.switched;
                    sticky=accepted;
                } else sticky.reset();
                if (!detection_dampening_state.accepted_detection) {
                    tracker->reset();resetPidControllers();target_lead_state.reset();
                    last_measurement_tick={};
                }
            }
            if (sticky.has_value() && sticky->detection.has_value()) {
                noteTargetGuardSelection(target_guard_state, target_guard_config, *sticky->detection);
            } else if (!guard_active || target_guard_miss == TargetGuardMissResult::Inactive) {
                (void)noteTargetGuardMiss(target_guard_state, target_guard_config);
            }
            if (target_guard_config.enable && target_guard_state.active.active) {
                const std::optional<std::pair<float, float>> guard_center = (sticky.has_value() && sticky->detection.has_value())
                    ? std::optional<std::pair<float, float>>(std::make_pair(sticky->detection->x, sticky->detection->y))
                    : (tracker->initialized() ? std::optional<std::pair<float, float>>(assoc_ref) : std::nullopt);
                guard_region = buildTargetGuardRegion(
                    target_guard_state,
                    target_guard_config,
                    capture_region,
                    guard_center);
            } else {
                guard_region.reset();
            }
            const SteadyClock::time_point lead_sample_time = frame_time;
            const bool selected_detection = sticky.has_value() && sticky->detection.has_value();
            const bool association_selected = association_enabled && association_pick.detection.has_value();
            std::optional<CaptureCropTarget> crop_target;
            if (selected_detection) {
                crop_target = CaptureCropTarget{
                    .bbox = sticky->detection->bbox,
                    .capture = capture_region,
                };
            }
            int previous_crop_size = initialEffectiveCaptureCropSize(config_, runtime, toggles.right_pressed);
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                if (shared_.adaptive_capture_crop_active == effective_adaptive_capture_crop
                    && shared_.adaptive_capture_crop_size > 0) {
                    previous_crop_size = shared_.adaptive_capture_crop_size;
                }
            }
            const int next_crop_size = updateEffectiveAdaptiveCaptureCropSize(
                config_,
                runtime,
                toggles.right_pressed,
                previous_crop_size,
                crop_target);
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                shared_.adaptive_capture_crop_size = next_crop_size;
                shared_.adaptive_capture_crop_active = effective_adaptive_capture_crop;
            }
            const bool target_switched = motion_stability ? motion_selection.switched : selected_detection
                && (sticky->switched
                    || (
                        !association_selected
                        && last_target_bbox.has_value()
                        && bboxIou(sticky->detection->bbox, *last_target_bbox) < 0.05F));
            const DetectionDampeningResult detection_dampening_result = motion_stability
                ? DetectionDampeningResult{.ready=motion_selection.ready,
                    .streak=detection_dampening_state.stable_frame_count,
                    .required_frames=detection_dampening_config.stable_frames}
                : debug_overlay_observe_active
                ? DetectionDampeningResult{
                    .ready = !detection_dampening_config.enable,
                    .streak = 0,
                    .required_frames = detection_dampening_config.stable_frames,
                }
                : noteDetectionDampeningSelection(
                    detection_dampening_state,
                    detection_dampening_config,
                    selected_detection ? sticky->detection : std::nullopt,
                    target_switched);
            const bool target_output_allowed = detection_dampening_result.ready;
            // Selection ran even if dampening returns before tracker/control.
            app_timings.select_s = secondsSince(select_start, SteadyClock::now());
            if (!debug_overlay_observe_active && !target_output_allowed && !motion_stability
                && !calibratedControlActive(runtime)) {
                resetPidControllers();
                tracker->reset();
                last_kalman_snap_count = 0;
                target_lead_state.reset();
                command_slot_.clear();
                const auto now_system = systemNow();
                int pending_cls = -1;
                std::pair<int, int> pending_focus = center;
                if (selected_detection) {
                    const auto& pending_detection = *sticky->detection;
                    pending_cls = pending_detection.cls;
                    pending_focus = {
                        clamp(static_cast<int>(std::lround(pending_detection.x)), 0, config_.screen_w - 1),
                        clamp(static_cast<int>(std::lround(pending_detection.y)), 0, config_.screen_h - 1),
                    };
                    active_target_cls = pending_detection.cls;
                    lost_frames = 0;
                    last_box_w = static_cast<float>(std::max(1, pending_detection.bbox[2] - pending_detection.bbox[0]));
                    last_box_h = static_cast<float>(std::max(1, pending_detection.bbox[3] - pending_detection.bbox[1]));
                    last_target_bbox = pending_detection.bbox;
                } else {
                    resetAimTrackingState(
                        lost_frames,
                        active_target_cls,
                        last_box_w,
                        last_box_h,
                        last_target_bbox,
                        last_pid_tick,
                        last_track_tick);
                }
                last_track_tick = {};
                const TargetAssociationDiagnostics association_diagnostics = target_association.diagnostics();
                {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    shared_.target_found = selected_detection;
                    shared_.target_cls = pending_cls;
                    shared_.target_speed = 0.0F;
                    shared_.pid_settled = false;
                    shared_.pid_settle_error_metric_px = 0.0F;
                    shared_.pid_settle_threshold_px = 0.0F;
                    shared_.lead_active = false;
                    shared_.lead_time_ms = 0.0F;
                    shared_.kalman_prediction_enable = false;
                    shared_.kalman_residual_px = 0.0F;
                    shared_.kalman_max_residual_px = 0.0F;
                    shared_.kalman_prediction_age_ms = 0.0F;
                    shared_.kalman_predicted_only_frames = 0;
                    shared_.kalman_snap_count = 0;
                    shared_.predictive_pid_latency_ms = 0.0F;
                    shared_.predictive_pid_horizon_ms = 0.0F;
                    shared_.predictive_pid_deadzone_active = false;
                    shared_.target_association_enable = target_association_config.enable;
                    shared_.target_association_active_id = association_diagnostics.active_id;
                    shared_.target_association_track_count = association_diagnostics.track_count;
                    shared_.target_association_locked = association_diagnostics.locked;
                    shared_.target_association_missing = association_diagnostics.locked_missing;
                    shared_.target_association_switch_count = association_diagnostics.switch_count;
                    shared_.detection_dampening_ready = detection_dampening_result.ready;
                    shared_.detection_dampening_streak = detection_dampening_result.streak;
                    shared_.detection_dampening_required_frames = detection_dampening_result.required_frames;
                    shared_.recoil_virtual_active = false;
                    shared_.recoil_virtual_dx = 0;
                    shared_.recoil_virtual_dy = 0;
                    shared_.aim_dx = 0;
                    shared_.aim_dy = 0;
                    shared_.last_target_full = pending_focus;
                    shared_.capture_focus_full = pending_focus;
                    shared_.target_time = selected_detection ? now_system : SystemClock::time_point{};
                    shared_.display_rate_servo = {};
                    shared_.tracking_strategy = trackingStrategyName(runtime.tracking_strategy);
                }
                if (debug_visuals_enabled) {
                    const auto preview_start = SteadyClock::now();
                    DebugPreviewSnapshot preview_snapshot = makeDebugPreviewSnapshot(
                        capture_region,
                        center,
                        detections,
                        selected_detection ? sticky->detection : std::nullopt);
                    preview_snapshot.guard_region = guard_region;
                    if (locked_point.has_value()) {
                        preview_snapshot.locked_point = *locked_point;
                    }
                    if (selected_detection) {
                        preview_snapshot.target_found = true;
                        preview_snapshot.target_cls = pending_cls;
                    }
                    publishDebugSnapshot(std::move(preview_snapshot));
                    app_timings.preview_s = secondsSince(preview_start, SteadyClock::now());
                }
                if (perf_) {
                    recordInferencePerf(
                        *perf_,
                        frame_age,
                        secondsSince(loop_start, SteadyClock::now()),
                        false,
                        selected_detection,
                        app_timings,
                        inference_result.timings,
                        std::nullopt);
                }
                continue;
            }
            if (!debug_overlay_observe_active && target_lead_config.enable) {
                if (target_switched) {
                    target_lead_state.reset();
                }
                if (selected_detection) {
                    noteTargetLeadSelection(target_lead_state, target_lead_config, *sticky->detection, lead_sample_time);
                } else {
                    noteTargetLeadMiss(target_lead_state, target_lead_config);
                }
            }
            app_timings.select_s = secondsSince(select_start, SteadyClock::now());

            if (debug_overlay_observe_active) {
                if (debug_overlay_ && debug_overlay_enabled) {
                    const auto preview_start = SteadyClock::now();
                    DebugPreviewSnapshot overlay_snapshot = makeDebugPreviewSnapshot(
                        capture_region,
                        center,
                        detections,
                        sticky.has_value() ? sticky->detection : std::nullopt);
                    overlay_snapshot.guard_region = guard_region;
                    if (sticky.has_value() && sticky->detection.has_value()) {
                        overlay_snapshot.target_found = true;
                        overlay_snapshot.target_cls = sticky->detection->cls;
                    }
                    debug_overlay_->publish(std::move(overlay_snapshot));
                    app_timings.preview_s = secondsSince(preview_start, SteadyClock::now());
                }
                if (perf_) {
                    recordInferencePerf(
                        *perf_,
                        frame_age,
                        secondsSince(loop_start, SteadyClock::now()),
                        false,
                        false,
                        app_timings,
                        inference_result.timings,
                        std::nullopt);
                }
                continue;
            }

            const auto tracker_start = SteadyClock::now();
            const SteadyClock::time_point now_tick = steadyNow();
            const float dt = clamp(
                last_track_tick == SteadyClock::time_point{}
                    ? kMinTrackDt
                    : static_cast<float>(secondsSince(last_track_tick, now_tick)),
                kMinTrackDt,
                kMaxTrackDt);
            last_track_tick = now_tick;
            tracker->predict(dt);

            bool trigger_fire = false;
            bool kalman_predicted_only = false;
            std::uint64_t kalman_snap_delta = 0;
            if (sticky.has_value() && sticky->detection.has_value()) {
                if (target_switched) {
                    resetPidControllers(now_tick);
                    last_kalman_snap_count = 0;
                }
                if (!tracking_enabled || target_switched) {
                    tracker->reset();
                }
                const float selected_box_w = static_cast<float>(std::max(
                    1,
                    sticky->detection->bbox[2] - sticky->detection->bbox[0]));
                const float kalman_snap_threshold_px = runtime.kalman_prediction_enable
                    ? std::max(kKalmanSnapMinPx, selected_box_w * kKalmanSnapBoxScale)
                    : 0.0F;
                tracker->update(sticky->detection->x, sticky->detection->y, kalman_snap_threshold_px);
                const TrackerDiagnostics diagnostics = tracker->diagnostics();
                if (diagnostics.snap_count >= last_kalman_snap_count) {
                    kalman_snap_delta = diagnostics.snap_count - last_kalman_snap_count;
                } else {
                    kalman_snap_delta = diagnostics.snap_count;
                }
                last_kalman_snap_count = diagnostics.snap_count;
                if (calibratedControlActive(runtime) && active_target_cls!=-1
                    && active_target_cls!=sticky->detection->cls) {
                    // A different aim point on the same person changes the
                    // coordinate anchor; it is not a burst of target velocity.
                    calibrated_controller.reanchorAimPoint();
                }
                active_target_cls = sticky->detection->cls;
                last_measurement_tick = lead_sample_time;
                lost_frames = 0;
                last_box_w = selected_box_w;
                last_box_h = static_cast<float>(std::max(1, sticky->detection->bbox[3] - sticky->detection->bbox[1]));
                last_target_bbox = sticky->detection->bbox;
                if (target_switched
                    && runtime.tracking_strategy != TrackingStrategy::LegacyPid
                    && runtime.ego_motion_reset_on_switch) {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    resetEgoMotionStateLocked(shared_);
                }
                if (triggerbot_monitor_active) {
                    trigger_fire = isTriggerbotArmed(*sticky->detection, center.first, center.second, triggerbot_config);
                }
                app_timings.tracker_update_s = secondsSince(tracker_start, SteadyClock::now());
            } else if (!tracking_enabled || !tracker->initialized()) {
                app_timings.tracker_update_s = secondsSince(tracker_start, SteadyClock::now());
                target_lead_state.reset();
                command_slot_.clear();
                const int reset_crop_size = initialEffectiveCaptureCropSize(config_, runtime, toggles.right_pressed);
                {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    clearAimStateLocked(
                        shared_,
                        center,
                        runtime.tracking_strategy,
                        reset_crop_size,
                        isAdaptiveCaptureCropActive(runtime, toggles.right_pressed),
                        runtime);
                }
                if (debug_visuals_enabled) {
                    const auto preview_start = SteadyClock::now();
                    DebugPreviewSnapshot preview_snapshot = makeDebugPreviewSnapshot(capture_region, center, detections);
                    preview_snapshot.guard_region = guard_region;
                    if (locked_point.has_value()) {
                        preview_snapshot.locked_point = *locked_point;
                    }
                    publishDebugSnapshot(std::move(preview_snapshot));
                    app_timings.preview_s = secondsSince(preview_start, SteadyClock::now());
                }
                if (perf_) {
                    recordInferencePerf(
                        *perf_,
                        frame_age,
                        secondsSince(loop_start, SteadyClock::now()),
                        false,
                        false,
                        app_timings,
                        inference_result.timings,
                        std::nullopt);
                }
                continue;
            } else {
                ++lost_frames;
                const bool prediction_expired = runtime.target_prediction_timeout_ms > 0.0F
                    && last_measurement_tick != SteadyClock::time_point{}
                    && secondsSince(last_measurement_tick, now_tick) * 1000.0 > runtime.target_prediction_timeout_ms;
                if (lost_frames > runtime.target_max_lost_frames || prediction_expired) {
                    app_timings.tracker_update_s = secondsSince(tracker_start, SteadyClock::now());
                    tracker->reset();
                    if (motion_stability) detection_dampening_state.reset();
                    last_kalman_snap_count = 0;
                    resetPidControllers();
                    resetAimTrackingState(
                        lost_frames,
                        active_target_cls,
                        last_box_w,
                        last_box_h,
                        last_target_bbox,
                        last_pid_tick,
                        last_track_tick);
                    target_guard_state.reset();
                    target_association.reset();
                    target_lead_state.reset();
                    command_slot_.clear();
                    const int reset_crop_size = initialEffectiveCaptureCropSize(config_, runtime, toggles.right_pressed);
                    {
                        std::lock_guard<std::mutex> lock(shared_.mutex);
                        clearAimStateLocked(
                            shared_,
                            center,
                            runtime.tracking_strategy,
                            reset_crop_size,
                            isAdaptiveCaptureCropActive(runtime, toggles.right_pressed),
                            runtime);
                    }
                    if (debug_visuals_enabled) {
                        const auto preview_start = SteadyClock::now();
                        DebugPreviewSnapshot preview_snapshot = makeDebugPreviewSnapshot(capture_region, center, detections);
                        preview_snapshot.guard_region = guard_region;
                        if (locked_point.has_value()) {
                            preview_snapshot.locked_point = *locked_point;
                        }
                        publishDebugSnapshot(std::move(preview_snapshot));
                        app_timings.preview_s = secondsSince(preview_start, SteadyClock::now());
                    }
                    if (perf_) {
                        recordInferencePerf(
                            *perf_,
                            frame_age,
                            secondsSince(loop_start, SteadyClock::now()),
                            false,
                            false,
                            app_timings,
                            inference_result.timings,
                            std::nullopt);
                    }
                    continue;
                }
                kalman_predicted_only = runtime.kalman_prediction_enable;
                app_timings.tracker_update_s = secondsSince(tracker_start, SteadyClock::now());
            }

            const TrackerDiagnostics tracker_diagnostics = tracker->diagnostics();
            const TargetAssociationDiagnostics association_diagnostics = target_association.diagnostics();
            if (perf_ && runtime.kalman_prediction_enable) {
                recordKalmanPerf(*perf_, tracker_diagnostics, kalman_predicted_only, kalman_snap_delta);
            }

            const auto aim_predict_start = SteadyClock::now();
            const TrackerState tracker_state = tracker->state();
            const bool use_legacy_pid = runtime.tracking_strategy == TrackingStrategy::LegacyPid;
            float predicted_x = tracker_state.x;
            float aim_y = tracker_state.y;
            if (motion_stability && !selected_detection && detection_dampening_state.confirmed
                && detection_dampening_state.accepted_detection) {
                const float horizon = static_cast<float>(secondsSince(detection_dampening_state.last_observation, now_tick));
                predicted_x = detection_dampening_state.accepted_detection->x + detection_dampening_state.vx*horizon;
                aim_y = detection_dampening_state.accepted_detection->y + detection_dampening_state.vy*horizon;
            }
            float speed = 0.0F;
            float pid_error_metric_px = 0.0F;
            float pid_threshold_px = 0.0F;
            bool pid_settled = false;
            float predictive_pid_latency_ms = 0.0F;
            float predictive_pid_horizon_ms = 0.0F;
            bool predictive_pid_deadzone_active = false;
            float desired_x = predicted_x - static_cast<float>(center.first);
            float desired_y = aim_y - static_cast<float>(center.second);

            float ff_scale = 0.0F;
            float vx = 0.0F;
            float vy = 0.0F;
            float servo_velocity_x = tracker_state.vx;
            float servo_velocity_y = tracker_state.vy;
            float servo_acceleration_x = tracker_state.ax;
            float servo_acceleration_y = tracker_state.ay;
            std::optional<TargetLeadPrediction> target_lead_prediction;
            const bool target_lead_locked = target_lead_config.enable && target_lead_state.active.active;
            const bool use_predictive_pid = runtime.tracking_strategy == TrackingStrategy::PredictivePid;
            const bool use_calibrated_control = calibratedControlActive(runtime);
            bool calibrated_output_valid = false;
            const bool use_modern_pid = !use_legacy_pid && !use_predictive_pid;
            if (use_modern_pid) {
                ff_scale = tracker->feedforwardScale();
            }
            if (target_lead_locked && !use_calibrated_control) {
                float extra_velocity_x = 0.0F;
                float extra_velocity_y = 0.0F;
                if (use_modern_pid) {
                    const float ctrl_sent_vx_ema = shared_.ctrl_sent_vx_ema.load(std::memory_order_relaxed);
                    const float ctrl_sent_vy_ema = shared_.ctrl_sent_vy_ema.load(std::memory_order_relaxed);
                    const std::pair<float, float> gate_point = target_lead_state.active.last_detected_point.value_or(
                        std::make_pair(tracker_state.x, tracker_state.y));
                    float ego_gate_x = 1.0F;
                    float ego_gate_y = 1.0F;
                    if (runtime.ego_motion_error_gate_enable) {
                        if (runtime.ego_motion_error_gate_normalize_by_box && runtime.ego_motion_error_gate_norm_threshold > 1e-6F) {
                            const float norm_box_w = std::max(1.0F, last_box_w);
                            const float norm_box_h = std::max(1.0F, last_box_h);
                            const float normalized_error_x = std::abs(gate_point.first - static_cast<float>(center.first)) / norm_box_w;
                            const float normalized_error_y = std::abs(gate_point.second - static_cast<float>(center.second)) / norm_box_h;
                            ego_gate_x = clamp(
                                1.0F - (normalized_error_x / runtime.ego_motion_error_gate_norm_threshold),
                                0.0F,
                                1.0F);
                            ego_gate_y = clamp(
                                1.0F - (normalized_error_y / runtime.ego_motion_error_gate_norm_threshold),
                                0.0F,
                                1.0F);
                        } else if (runtime.ego_motion_error_gate_px > 1e-6F) {
                            ego_gate_x = clamp(
                                1.0F - (std::abs(gate_point.first - static_cast<float>(center.first)) / runtime.ego_motion_error_gate_px),
                                0.0F,
                                1.0F);
                            ego_gate_y = clamp(
                                1.0F - (std::abs(gate_point.second - static_cast<float>(center.second)) / runtime.ego_motion_error_gate_px),
                                0.0F,
                                1.0F);
                        }
                    }
                    if (runtime.ego_motion_comp_enable && ff_scale > 0.0F) {
                        extra_velocity_x = clamp(
                            ctrl_sent_vx_ema * runtime.ego_motion_comp_gain_x * ff_scale * ego_gate_x,
                            -kEgoMotionCompMaxPxS,
                            kEgoMotionCompMaxPxS);
                        extra_velocity_y = clamp(
                            ctrl_sent_vy_ema * runtime.ego_motion_comp_gain_y * ff_scale * ego_gate_y,
                            -kEgoMotionCompMaxPxS,
                            kEgoMotionCompMaxPxS);
                    }
                }
                target_lead_prediction = predictTargetLead(
                    target_lead_state,
                    target_lead_config,
                    now_tick,
                    target_lead_config.auto_latency_enable
                        ? shared_.cmd_send_latency_ema_s.load(std::memory_order_relaxed)
                        : 0.0F,
                    std::max(0.0F, runtime.prediction_time),
                    extra_velocity_x,
                    extra_velocity_y,
                    config_.screen_w,
                    config_.screen_h);
                if (target_lead_prediction.has_value()) {
                    predicted_x = target_lead_prediction->predicted_point.first;
                    aim_y = target_lead_prediction->predicted_point.second;
                    vx = target_lead_prediction->velocity_x;
                    vy = target_lead_prediction->velocity_y;
                    servo_velocity_x = vx;
                    servo_velocity_y = vy;
                    servo_acceleration_x = 0.0F;
                    servo_acceleration_y = 0.0F;
                    speed = std::sqrt((vx * vx) + (vy * vy));
                    desired_x = predicted_x - static_cast<float>(center.first);
                    desired_y = aim_y - static_cast<float>(center.second);
                }
            }
            if (use_modern_pid && !target_lead_prediction.has_value()) {
                ff_scale = tracker->feedforwardScale();
                const float ctrl_sent_vx_ema = shared_.ctrl_sent_vx_ema.load(std::memory_order_relaxed);
                const float ctrl_sent_vy_ema = shared_.ctrl_sent_vy_ema.load(std::memory_order_relaxed);
                vx = tracker_state.vx;
                vy = tracker_state.vy;
                const float prediction_time = target_lead_config.enable ? 0.0F : std::max(0.0F, runtime.prediction_time);
                const float base_predicted_x = tracker_state.x + (vx * prediction_time);
                const float base_predicted_y = tracker_state.y + (vy * prediction_time);
                const float base_aim_y = base_predicted_y;
                float ego_gate_x = 1.0F;
                float ego_gate_y = 1.0F;
                if (runtime.ego_motion_error_gate_enable) {
                    if (runtime.ego_motion_error_gate_normalize_by_box && runtime.ego_motion_error_gate_norm_threshold > 1e-6F) {
                        const float norm_box_w = std::max(1.0F, last_box_w);
                        const float norm_box_h = std::max(1.0F, last_box_h);
                        const float normalized_error_x = std::abs(base_predicted_x - static_cast<float>(center.first)) / norm_box_w;
                        const float normalized_error_y = std::abs(base_aim_y - static_cast<float>(center.second)) / norm_box_h;
                        ego_gate_x = clamp(
                            1.0F - (normalized_error_x / runtime.ego_motion_error_gate_norm_threshold),
                            0.0F,
                            1.0F);
                        ego_gate_y = clamp(
                            1.0F - (normalized_error_y / runtime.ego_motion_error_gate_norm_threshold),
                            0.0F,
                            1.0F);
                    } else if (runtime.ego_motion_error_gate_px > 1e-6F) {
                        ego_gate_x = clamp(
                            1.0F - (std::abs(base_predicted_x - static_cast<float>(center.first)) / runtime.ego_motion_error_gate_px),
                            0.0F,
                            1.0F);
                        ego_gate_y = clamp(
                            1.0F - (std::abs(base_aim_y - static_cast<float>(center.second)) / runtime.ego_motion_error_gate_px),
                            0.0F,
                            1.0F);
                    }
                }
                if (runtime.ego_motion_comp_enable && ff_scale > 0.0F) {
                    const float ego_vx = clamp(
                        ctrl_sent_vx_ema * runtime.ego_motion_comp_gain_x * ff_scale * ego_gate_x,
                        -kEgoMotionCompMaxPxS,
                        kEgoMotionCompMaxPxS);
                    const float ego_vy = clamp(
                        ctrl_sent_vy_ema * runtime.ego_motion_comp_gain_y * ff_scale * ego_gate_y,
                        -kEgoMotionCompMaxPxS,
                        kEgoMotionCompMaxPxS);
                    vx += ego_vx;
                    vy += ego_vy;
                }
                speed = std::sqrt((vx * vx) + (vy * vy));
                if (speed > kMaxTrackSpeedPxS && speed > 1e-6F) {
                    const float speed_scale = kMaxTrackSpeedPxS / speed;
                    vx *= speed_scale;
                    vy *= speed_scale;
                    speed = kMaxTrackSpeedPxS;
                }
                predicted_x = tracker_state.x + (vx * prediction_time);
                aim_y = tracker_state.y + (vy * prediction_time);
                servo_velocity_x = vx;
                servo_velocity_y = vy;
                servo_acceleration_x = tracker_state.ax;
                servo_acceleration_y = tracker_state.ay;
                desired_x = predicted_x - static_cast<float>(center.first);
                desired_y = aim_y - static_cast<float>(center.second);
            }
            app_timings.aim_predict_s = secondsSince(aim_predict_start, SteadyClock::now());

            const bool virtual_recoil_command_active =
                recoilTrackingOwnsOutput(runtime, target_output_allowed, engage_active);
            RecoilAimOffsetResult virtual_recoil{};
            if (virtual_recoil_command_active) {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                // Firing progress survives target switches and tracking resets.
                virtual_recoil.offset_x = shared_.recoil.aim_offset_x;
                virtual_recoil.offset_y = shared_.recoil.aim_offset_y;
                virtual_recoil.active = virtual_recoil.offset_x != 0 || virtual_recoil.offset_y != 0;
                virtual_recoil.dx = static_cast<int>(std::lround(virtual_recoil.offset_x));
                virtual_recoil.dy = static_cast<int>(std::lround(virtual_recoil.offset_y));
                if (runtime.recoil_mode == RecoilMode::AdvancedProfile)
                    shared_.pending_recoil = {};
            }
            if (virtual_recoil.active) {
                predicted_x += static_cast<float>(virtual_recoil.offset_x);
                aim_y += static_cast<float>(virtual_recoil.offset_y);
                desired_x = predicted_x - static_cast<float>(center.first);
                desired_y = aim_y - static_cast<float>(center.second);
            }
            if (replay) replay_result.recoil_tracking_offset =
                {virtual_recoil.offset_x, virtual_recoil.offset_y};

            const auto aim_pid_start = SteadyClock::now();
            const float pid_dt = clamp(
                last_pid_tick == SteadyClock::time_point{}
                    ? kMinTrackDt
                    : static_cast<float>(secondsSince(last_pid_tick, now_tick)),
                kMinTrackDt,
                kMaxTrackDt);
            last_pid_tick = now_tick;
            int dx = 0;
            int dy = 0;
            if (use_calibrated_control) {
                std::optional<std::pair<float, float>> accepted_error;
                if (selected_detection) accepted_error = std::make_pair(
                    sticky->detection->x - center.first, sticky->detection->y - center.second);
                CalibratedControlResult response;
                {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    response = calibrated_controller.update(runtime, accepted_error, frame_time,
                        now_tick, shared_.delivered_motion);
                }
                calibrated_output_valid = response.valid;
                servo_velocity_x = response.counts_per_second_x;
                servo_velocity_y = response.counts_per_second_y;
                servo_acceleration_x = servo_acceleration_y = 0;
                // Rate-mode movement is integrated only by AimCommandScheduler.
                desired_x = desired_y = 0;
                predicted_x = center.first + response.error_x;
                aim_y = center.second + response.error_y;
                speed = std::hypot(response.velocity_x, response.velocity_y);
                pid_error_metric_px = std::max(std::abs(response.error_x), std::abs(response.error_y));
                pid_settled = response.valid;
            } else if (use_legacy_pid) {
                const LegacyPidConfig legacy_pid_config = buildLegacyPidConfig(runtime);
                const LegacyPidAxisResult legacy_x = updateLegacyPidAxis(
                    legacy_pid_x,
                    legacy_pid_config,
                    predicted_x - static_cast<float>(center.first),
                    pid_dt,
                    last_box_w,
                    static_cast<float>(std::max(1, capture_region.width)));
                const LegacyPidAxisResult legacy_y = updateLegacyPidAxis(
                    legacy_pid_y,
                    legacy_pid_config,
                    aim_y - static_cast<float>(center.second),
                    pid_dt,
                    last_box_w,
                    static_cast<float>(std::max(1, capture_region.width)));
                const LegacyPidStatus legacy_status = makeLegacyPidStatus(legacy_x, legacy_y);
                desired_x = runtime.pid_enable ? legacy_x.output : legacy_x.error_px;
                desired_y = runtime.pid_enable ? legacy_y.output : legacy_y.error_px;
                speed = legacy_status.speed;
                pid_settled = legacy_status.settled;
                pid_error_metric_px = legacy_status.error_metric_px;
                pid_threshold_px = legacy_status.threshold_px;
            } else if (use_predictive_pid) {
                const float raw_error_x = predicted_x - static_cast<float>(center.first);
                const float raw_error_y = aim_y - static_cast<float>(center.second);
                if (runtime.pid_enable) {
                    float measured_latency_s = 0.0F;
                    if (!target_lead_prediction.has_value() && frame_time != SteadyClock::time_point{}) {
                        const float measurement_age_s = std::max(0.0F, static_cast<float>(secondsSince(frame_time, now_tick)));
                        const float expected_send_s = std::max(
                            0.0F,
                            shared_.cmd_send_latency_ema_s.load(std::memory_order_relaxed));
                        measured_latency_s = measurement_age_s + expected_send_s;
                    }
                    const PredictivePidResult predictive = predictive_pid.update(
                        raw_error_x,
                        raw_error_y,
                        pid_dt,
                        measured_latency_s,
                        last_box_w,
                        last_box_h);
                    if (runtime.predictive_pid_human_motion_enable) {
                        const SigmaDriftResult human_motion = sigma_drift.update(
                            predictive.output_x,
                            predictive.output_y,
                            predictive.fused_error_x,
                            predictive.fused_error_y,
                            pid_dt,
                            last_box_w,
                            last_box_h);
                        desired_x = human_motion.output_x;
                        desired_y = human_motion.output_y;
                    } else {
                        desired_x = predictive.output_x;
                        desired_y = predictive.output_y;
                    }
                    predictive_pid_latency_ms = predictive.latency_s * 1000.0F;
                    predictive_pid_horizon_ms = predictive.horizon_s * 1000.0F;
                    predictive_pid_deadzone_active = predictive.deadzone_active_x || predictive.deadzone_active_y;
                    speed = std::sqrt(
                        (predictive.velocity_x * predictive.velocity_x)
                        + (predictive.velocity_y * predictive.velocity_y));
                    servo_velocity_x = predictive.velocity_x;
                    servo_velocity_y = predictive.velocity_y;
                    servo_acceleration_x = predictive.acceleration_x;
                    servo_acceleration_y = predictive.acceleration_y;
                    pid_error_metric_px = std::max(
                        std::abs(predictive.fused_error_x),
                        std::abs(predictive.fused_error_y));
                    pid_threshold_px = runtime.predictive_pid_output_limit;
                } else {
                    desired_x = raw_error_x;
                    desired_y = raw_error_y;
                    speed = 0.0F;
                    pid_error_metric_px = std::max(std::abs(raw_error_x), std::abs(raw_error_y));
                    pid_threshold_px = 0.0F;
                }
                pid_settled = true;
            } else {
                const PIDSettleDecision pid_settle = updatePidSettleState(
                    pid_settle_state,
                    buildPidSettleConfig(runtime),
                    pidSettleErrorMetricPx(
                        predicted_x,
                        aim_y,
                        static_cast<float>(center.first),
                        static_cast<float>(center.second)),
                    last_box_w,
                    static_cast<float>(std::max(1, capture_region.width)));
                if (runtime.pid_enable && pid_settle.just_unsettled) {
                    pid_x.clearIntegral();
                    pid_y.clearIntegral();
                }

                const bool pid_integrate = runtime.pid_enable && std::abs(runtime.ki) > 1e-12F && pid_settle.integrate;
                const float pid_term_x = runtime.pid_enable
                    ? (pid_x.update(0.0F, static_cast<float>(center.first) - predicted_x, pid_dt, pid_integrate) * pid_settle.pid_output_scale)
                    : (predicted_x - static_cast<float>(center.first));
                const float pid_term_y = runtime.pid_enable
                    ? (pid_y.update(0.0F, static_cast<float>(center.second) - aim_y, pid_dt, pid_integrate) * pid_settle.pid_output_scale)
                    : (aim_y - static_cast<float>(center.second));
                const float ff_x = (vx * dt) * ff_scale;
                const float ff_y = (vy * dt) * ff_scale;
                desired_x = pid_term_x + ff_x;
                desired_y = pid_term_y + ff_y;
                pid_settled = pid_settle.settled;
                pid_error_metric_px = pid_settle.error_metric_px;
                pid_threshold_px = pid_settle.dynamic_threshold_px;
            }

            if (runtime.kalman_prediction_enable
                && !use_calibrated_control
                && tracker_diagnostics.kalman_active
                && !target_lead_prediction.has_value()) {
                if (tracker_diagnostics.measurement_updates >= kKalmanServoWarmupMeasurements) {
                    servo_velocity_x = tracker_state.vx;
                    servo_velocity_y = tracker_state.vy;
                    servo_acceleration_x = 0.0F;
                    servo_acceleration_y = 0.0F;
                    speed = std::sqrt((servo_velocity_x * servo_velocity_x) + (servo_velocity_y * servo_velocity_y));
                } else {
                    servo_velocity_x = 0.0F;
                    servo_velocity_y = 0.0F;
                    servo_acceleration_x = 0.0F;
                    servo_acceleration_y = 0.0F;
                }
            }

            dx = engage_active
                ? static_cast<int>(std::lround(clamp(
                    desired_x,
                    -static_cast<float>(runtime.raw_max_step_x),
                    static_cast<float>(runtime.raw_max_step_x))))
                : 0;
            dy = engage_active
                ? static_cast<int>(std::lround(clamp(desired_y, -static_cast<float>(runtime.raw_max_step_y), static_cast<float>(runtime.raw_max_step_y))))
                : 0;
            if (use_predictive_pid && runtime.pid_enable && !use_calibrated_control) {
                predictive_pid.commitOutput(static_cast<float>(dx), static_cast<float>(dy));
                if (runtime.predictive_pid_human_motion_enable) {
                    sigma_drift.commitOutput(static_cast<float>(dx), static_cast<float>(dy));
                }
            }
            app_timings.aim_pid_s = secondsSince(aim_pid_start, SteadyClock::now());

            const auto aim_sync_start = SteadyClock::now();
            const int focus_x = clamp(static_cast<int>(std::lround(tracker_state.x)), 0, config_.screen_w - 1);
            const int focus_y = clamp(static_cast<int>(std::lround(tracker_state.y)), 0, config_.screen_h - 1);
            const int default_target_cls = runtime.aim_mode == AimMode::Hybrid
                ? (aim_pool.using_head_candidates ? 1 : 0)
                : aimModeTargetClass(runtime.aim_mode);
            const int selected_cls = active_target_cls != -1 ? active_target_cls : default_target_cls;
            const auto now_system = systemNow();

            const auto prediction_deadline = use_calibrated_control
                ? last_measurement_tick + std::chrono::duration_cast<SteadyClock::duration>(
                    std::chrono::duration<double>(calibratedPredictionTimeoutSeconds(runtime)))
                : motion_stability ? last_measurement_tick + std::chrono::duration_cast<SteadyClock::duration>(
                    std::chrono::duration<double,std::milli>(runtime.motion_prediction_timeout_ms)) : SteadyClock::time_point{};
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                shared_.target_found = true;
                shared_.target_cls = selected_cls;
                shared_.target_speed = speed;
                shared_.pid_settled = pid_settled;
                shared_.pid_settle_error_metric_px = pid_error_metric_px;
                shared_.pid_settle_threshold_px = pid_threshold_px;
                shared_.lead_active = target_lead_prediction.has_value() && target_lead_prediction->active;
                shared_.lead_time_ms = target_lead_prediction.has_value() ? (target_lead_prediction->lead_time_s * 1000.0F) : 0.0F;
                shared_.kalman_prediction_enable = runtime.kalman_prediction_enable && tracker_diagnostics.kalman_active;
                shared_.kalman_residual_px = tracker_diagnostics.residual_px;
                shared_.kalman_max_residual_px = tracker_diagnostics.max_residual_px;
                shared_.kalman_prediction_age_ms = tracker_diagnostics.prediction_age_s * 1000.0F;
                shared_.kalman_predicted_only_frames = tracker_diagnostics.predicted_only_frames;
                shared_.kalman_snap_count = tracker_diagnostics.snap_count;
                shared_.predictive_pid_latency_ms = predictive_pid_latency_ms;
                shared_.predictive_pid_horizon_ms = predictive_pid_horizon_ms;
                shared_.predictive_pid_deadzone_active = predictive_pid_deadzone_active;
                shared_.target_association_enable = target_association_config.enable;
                shared_.target_association_active_id = association_diagnostics.active_id;
                shared_.target_association_track_count = association_diagnostics.track_count;
                shared_.target_association_locked = association_diagnostics.locked;
                shared_.target_association_missing = association_diagnostics.locked_missing;
                shared_.target_association_switch_count = association_diagnostics.switch_count;
                shared_.detection_dampening_ready = detection_dampening_result.ready;
                shared_.detection_dampening_streak = detection_dampening_result.streak;
                shared_.detection_dampening_required_frames = detection_dampening_result.required_frames;
                shared_.recoil_virtual_active = virtual_recoil.active;
                shared_.recoil_virtual_dx = virtual_recoil.dx;
                shared_.recoil_virtual_dy = virtual_recoil.dy;
                if (virtual_recoil.active) {
                    ++shared_.recoil_virtual_apply_count;
                }
                shared_.aim_dx = dx;
                shared_.aim_dy = dy;
                shared_.last_target_full = {focus_x, focus_y};
                shared_.capture_focus_full = {focus_x, focus_y};
                shared_.target_time = now_system;
                shared_.display_rate_servo = DisplayRateServoState{
                    .valid = target_output_allowed
                        && (!use_calibrated_control || calibrated_output_valid)
                        && !(!use_calibrated_control && use_predictive_pid
                            && runtime.pid_enable
                            && runtime.predictive_pid_human_motion_enable),
                    .target_x = predicted_x,
                    .target_y = aim_y,
                    .velocity_x = servo_velocity_x,
                    .velocity_y = servo_velocity_y,
                    .acceleration_x = servo_acceleration_x,
                    .acceleration_y = servo_acceleration_y,
                    .target_cls = selected_cls,
                    .updated_at = now_tick,
                    .acquire_started = acquire_started,
                    .frame_ready = frame_ready,
                    .capture_done = capture_done,
                    .frame_time = gpu_packet.has_value() ? gpu_packet->capture_time : cpu_packet->capture_time,
                    .capture_time = gpu_packet.has_value() ? gpu_packet->capture_time : cpu_packet->capture_time,
                    .source_id = source_id,
                    .observation_time = last_measurement_tick,
                    .expires_at = prediction_deadline,
                    .calibrated_error_x = predicted_x - center.first,
                    .calibrated_error_y = aim_y - center.second,
                    .calibrated_target_width = std::max(1.0F, std::min(last_box_w, last_box_h)),
                    .calibrated_reference_epoch = calibrated_controller.referenceEpoch(),
                    .calibrated_reference_seed = reference_seed,
                    .calibrated_reference_fresh = selected_detection,
                };
                shared_.tracking_strategy = trackingStrategyName(runtime.tracking_strategy);
            }
            app_timings.aim_sync_s = secondsSince(aim_sync_start, SteadyClock::now());

            if (debug_visuals_enabled) {
                const auto preview_start = SteadyClock::now();
                DebugPreviewSnapshot preview_snapshot = makeDebugPreviewSnapshot(
                    capture_region,
                    center,
                    detections,
                    sticky.has_value() ? sticky->detection : std::nullopt);
                preview_snapshot.guard_region = guard_region;
                if (locked_point.has_value()) {
                    preview_snapshot.locked_point = *locked_point;
                }
                preview_snapshot.predicted_point = std::make_pair(predicted_x, aim_y);
                if (runtime.kalman_prediction_enable && tracker_diagnostics.kalman_active) {
                    preview_snapshot.kalman_filtered_point = std::make_pair(tracker_state.x, tracker_state.y);
                    preview_snapshot.kalman_predicted_point = std::make_pair(predicted_x, aim_y);
                    if (!target_lead_prediction.has_value() && sticky.has_value() && sticky->detection.has_value()) {
                        preview_snapshot.detected_point = std::make_pair(sticky->detection->x, sticky->detection->y);
                    }
                }
                if (target_lead_prediction.has_value()) {
                    preview_snapshot.detected_point = target_lead_prediction->detected_point;
                    preview_snapshot.lead_time_s = target_lead_prediction->lead_time_s;
                    preview_snapshot.lead_active = target_lead_prediction->active;
                    preview_snapshot.detected_point_stale = target_lead_prediction->detected_point_stale;
                }
                preview_snapshot.target_found = true;
                preview_snapshot.target_cls = selected_cls;
                preview_snapshot.target_speed = speed;
                publishDebugSnapshot(std::move(preview_snapshot));
                app_timings.preview_s = secondsSince(preview_start, SteadyClock::now());
            }

            const auto queue_start = SteadyClock::now();
            if (!target_output_allowed) {
                if (!use_calibrated_control) resetPidControllers();
                command_slot_.clear();
            }
            if (target_output_allowed && (engage_active || trigger_fire)) {
                command_slot_.put(CommandPacket{
                    .dx = dx,
                    .dy = dy,
                    .acquire_started = acquire_started,
                    .frame_ready = frame_ready,
                    .capture_done = capture_done,
                    .cmd_generated = replay ? steadyNow() : queue_start,
                    .generated_at = now_system,
                    .frame_time = gpu_packet.has_value() ? gpu_packet->capture_time : cpu_packet->capture_time,
                    .capture_time = gpu_packet.has_value() ? gpu_packet->capture_time : cpu_packet->capture_time,
                    .target_detected = true,
                    .synthetic_recoil = false,
                    .trigger_fire = trigger_fire,
                    .source_id = source_id,
                    .observation_time = last_measurement_tick,
                    .expires_at = prediction_deadline,
                });
                app_timings.queue_s = secondsSince(queue_start, SteadyClock::now());
            }
            if (perf_) {
                const SteadyClock::time_point pipe_origin = capture_done != SteadyClock::time_point{} ? capture_done : frame_time;
                const SteadyClock::time_point pipe_end = SteadyClock::now();
                recordInferencePerf(
                    *perf_,
                    frame_age,
                    secondsSince(loop_start, SteadyClock::now()),
                    false,
                    true,
                    app_timings,
                    inference_result.timings,
                    pipe_origin == SteadyClock::time_point{} ? std::nullopt : std::optional<double>(secondsSince(pipe_origin, pipe_end)));
            }
        }
    } catch (const std::exception& ex) {
        if (replay) throw;
        std::cerr << "[inference] loop failed: " << ex.what() << "\n";
        stop();
    }

}

void DeltaApp::recoilLoop() {
    if (!recoil_scheduler_) {
        return;
    }

    for (;;) {
        RuntimeConfig runtime = runtime_store_.snapshot();
        bool running = true;
        bool recoil_enabled = false;
        bool left_pressed = false;
        bool x1_pressed = false;
        bool mode_active = false;
        bool hold_engage_toggle = false;
        {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            running = shared_.running;
            recoil_enabled = shared_.toggles.recoil_tune_fallback;
            left_pressed = shared_.toggles.left_pressed;
            x1_pressed = shared_.toggles.x1_pressed;
            mode_active = shared_.toggles.mode != 0;
            hold_engage_toggle = shared_.toggles.left_hold_engage;
        }
        if (!running) {
            break;
        }

        const RecoilSchedulerUpdate update = recoil_scheduler_->tick(runtime, recoil_enabled, left_pressed, x1_pressed);
        {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            if (!shared_.running) {
                break;
            }
            const int last_applied_dx = shared_.recoil.last_applied_dx;
            const int last_applied_dy = shared_.recoil.last_applied_dy;
            const int last_applied_shot_index = shared_.recoil.last_applied_shot_index;
            const std::uint64_t apply_count = shared_.recoil.apply_count;
            shared_.recoil = update.state;
            shared_.recoil.mode_active = mode_active;
            shared_.recoil.hold_engage_toggle = hold_engage_toggle;
            shared_.recoil.last_applied_dx = last_applied_dx;
            shared_.recoil.last_applied_dy = last_applied_dy;
            shared_.recoil.last_applied_shot_index = last_applied_shot_index;
            shared_.recoil.apply_count = apply_count;
            if (update.clear_pending) {
                shared_.pending_recoil = {};
            }
            shared_.pending_recoil.dx += update.delta.dx;
            shared_.pending_recoil.dy += update.delta.dy;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void DeltaApp::controlLoop() {
    if (!input_sender_) {
        return;
    }

    ScopedTimerResolution control_timer_resolution(1);
    Win32HotkeySource hotkeys;
    InputSnapshot previous{};
    SteadyClock::time_point last_mode_toggle{};
    SteadyClock::time_point last_aim_mode_toggle{};
    SteadyClock::time_point last_hold_toggle{};
    SteadyClock::time_point last_recoil_toggle{};
    SteadyClock::time_point last_triggerbot_toggle{};
    SystemClock::time_point last_trigger_click{};
    SteadyClock::time_point last_target_send_tick{};
    AimCommandScheduler aim_scheduler;
    LegacyRecoilOutput legacy_recoil_output;
    const double primary_refresh_hz = detectPrimaryDisplayRefreshHz();
    MouseSenderConfig last_sender_config{};
    bool sender_config_initialized = false;
    const auto center = screenCenter(config_);

    for (;;) {
        {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            if (!shared_.running) {
                break;
            }
        }

        const auto steady_now = SteadyClock::now();
        const auto system_now = SystemClock::now();
        const InputSnapshot snapshot = hotkeys.poll();
        RuntimeConfig runtime = runtime_store_.snapshot();

        if (snapshot.insert_pressed) {
            stop();
            break;
        }

        bool triggerbot_toggle = false;
        bool aim_mode_changed = false;
        AimMode next_aim_mode = runtime.aim_mode;
        {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            shared_.toggles.left_pressed = snapshot.left_pressed;
            shared_.toggles.right_pressed = snapshot.right_pressed;
            shared_.toggles.x1_pressed = snapshot.x1_pressed;

            if (risingEdge(snapshot.x2_pressed, previous.x2_pressed) && (steady_now - last_mode_toggle) >= kToggleCooldown) {
                shared_.toggles.mode = (shared_.toggles.mode + 1) % 2;
                last_mode_toggle = steady_now;
                const int mode = shared_.toggles.mode;
                if (mode == 0) {
                    command_slot_.clear();
                    aim_scheduler.reset();
                    clearAimStateLocked(
                        shared_,
                        center,
                        runtime.tracking_strategy,
                        initialEffectiveCaptureCropSize(config_, runtime, snapshot.right_pressed),
                        isAdaptiveCaptureCropActive(runtime, snapshot.right_pressed),
                        runtime);
                }
                if (config_.debug_log) {
                    std::cout << "[control] Mode: " << mode << " (" << (mode == 1 ? "ACTIVE" : "OFF") << ")\n";
                }
                playToggleBeep(mode == 1 ? 1000 : 500);
            }
            if (risingEdge(snapshot.f4_pressed, previous.f4_pressed) && (steady_now - last_aim_mode_toggle) >= kToggleCooldown) {
                next_aim_mode = nextAimMode(runtime.aim_mode);
                last_aim_mode_toggle = steady_now;
                aim_mode_changed = true;
                command_slot_.clear();
                aim_scheduler.reset();
                clearAimStateLocked(
                    shared_,
                    center,
                    runtime.tracking_strategy,
                    initialEffectiveCaptureCropSize(config_, runtime, snapshot.right_pressed),
                    isAdaptiveCaptureCropActive(runtime, snapshot.right_pressed),
                    runtime);
            }
            if (risingEdge(snapshot.f6_pressed, previous.f6_pressed) && (steady_now - last_hold_toggle) >= kToggleCooldown) {
                shared_.toggles.left_hold_engage = !shared_.toggles.left_hold_engage;
                last_hold_toggle = steady_now;
                if (shared_.toggles.left_hold_engage && !isLeftHoldEngageSatisfied(
                        true,
                        runtime.left_hold_engage_button,
                        shared_.toggles.left_pressed,
                        shared_.toggles.right_pressed,
                        shared_.toggles.x1_pressed)) {
                    command_slot_.clear();
                    aim_scheduler.reset();
                    clearAimStateLocked(
                        shared_,
                        center,
                        runtime.tracking_strategy,
                        initialEffectiveCaptureCropSize(config_, runtime, snapshot.right_pressed),
                        isAdaptiveCaptureCropActive(runtime, snapshot.right_pressed),
                        runtime);
                }
                if (config_.debug_log) {
                    std::cout << "[control] HoldEngage: " << (shared_.toggles.left_hold_engage ? "ON" : "OFF") << "\n";
                }
                playToggleBeep(shared_.toggles.left_hold_engage ? 1400 : 700);
            }
            if (risingEdge(snapshot.f7_pressed, previous.f7_pressed) && (steady_now - last_recoil_toggle) >= kToggleCooldown) {
                shared_.toggles.recoil_tune_fallback = !shared_.toggles.recoil_tune_fallback;
                last_recoil_toggle = steady_now;
                if (config_.debug_log) {
                    std::cout << "[control] RecoilTuneFallback: " << (shared_.toggles.recoil_tune_fallback ? "ON" : "OFF") << "\n";
                }
                playToggleBeep(shared_.toggles.recoil_tune_fallback ? 1500 : 800);
            }
            if (risingEdge(snapshot.f8_pressed, previous.f8_pressed) && (steady_now - last_triggerbot_toggle) >= kToggleCooldown) {
                last_triggerbot_toggle = steady_now;
                triggerbot_toggle = true;
            }
        }
        previous = snapshot;

        if (aim_mode_changed) {
            runtime.aim_mode = next_aim_mode;
            runtime_store_.update(runtime);
            if (config_.debug_log) {
                std::cout << "[control] AimMode: " << aimModeLabel(runtime.aim_mode)
                          << " (" << aimModeName(runtime.aim_mode) << ")\n";
            }
            playToggleBeep(aimModeBeepFrequency(runtime.aim_mode));
        }

        if (triggerbot_toggle) {
            runtime.triggerbot_enable = !runtime.triggerbot_enable;
            runtime_store_.update(runtime);
            if (config_.debug_log) {
                std::cout << "[control] TriggerBot: " << (runtime.triggerbot_enable ? "ON" : "OFF") << "\n";
            }
            playToggleBeep(runtime.triggerbot_enable ? 1600 : 900);
        }
        if (mouse_move_suppressor_) {
            mouse_move_suppressor_->setDebugLogging(runtime.mouse_move_suppress_on_fire_debug);
            mouse_move_suppressor_->setSuppressionActive(
                shouldSuppressMouseMoveOnFire(
                    runtime.mouse_move_suppress_on_fire_enable,
                    snapshot.left_pressed,
                    snapshot.x1_pressed));
            const MouseMoveSuppressionStatus status = mouse_move_suppressor_->snapshot();
            std::lock_guard<std::mutex> lock(shared_.mutex);
            shared_.mouse_move_suppress_supported = status.supported;
            shared_.mouse_move_suppress_active = status.active;
            shared_.mouse_move_suppress_count = status.suppressed_count;
        }
        const TriggerbotConfig triggerbot_config = buildTriggerbotConfig(runtime);

        const MouseSenderConfig sender_config{
            .method = runtime.mouse_output_method,
            .serial_port = runtime.serial_mouse_port,
            .serial_baud = runtime.serial_mouse_baud,
            .reconnect_token = runtime_store_.inputReconnectToken(),
            .gain_x = runtime.sendinput_gain_x,
            .gain_y = runtime.sendinput_gain_y,
            .max_step = runtime.sendinput_max_step,
        };
        const bool serial_connection_change = !sender_config_initialized
            || sender_config.method != last_sender_config.method
            || sender_config.serial_port != last_sender_config.serial_port
            || sender_config.serial_baud != last_sender_config.serial_baud
            || sender_config.reconnect_token != last_sender_config.reconnect_token;
        const bool sender_config_changed = serial_connection_change
            || sender_config.gain_x != last_sender_config.gain_x
            || sender_config.gain_y != last_sender_config.gain_y
            || sender_config.max_step != last_sender_config.max_step;
        if (sender_config_changed) {
            if (serial_connection_change) {
                command_slot_.clear();
                aim_scheduler.reset();
                {
                    std::lock_guard<std::mutex> lock(shared_.mutex);
                    shared_.pending_recoil = {};
                    shared_.mouse_output_method = mouseOutputMethodName(sender_config.method);
                    shared_.mouse_output_status = sender_config.method == MouseOutputMethod::Serial
                        ? "connecting"
                        : "ready";
                    shared_.serial_mouse_connected = false;
                    shared_.serial_mouse_error.clear();
                }
            }
            input_sender_->configure(sender_config);
            if (serial_connection_change) {
                // Commands generated while a serial device was opening may already be stale.
                command_slot_.clear();
                std::lock_guard<std::mutex> lock(shared_.mutex);
                shared_.pending_recoil = {};
            }
            const InputSenderStatus sender_status = input_sender_->status();
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                shared_.mouse_output_method = mouseOutputMethodName(sender_status.method);
                shared_.mouse_output_status = inputSenderStateName(sender_status.state);
                shared_.serial_mouse_connected = sender_status.serial_connected;
                shared_.serial_mouse_error = sender_status.error;
            }
            last_sender_config = sender_config;
            sender_config_initialized = true;
        }

        ToggleState toggles{};
        bool target_detected = false;
        bool target_output_allowed = false;
        bool virtual_recoil_target_active = false;
        PendingRecoilDelta pending_recoil{};
        RecoilRuntimeState recoil_state{};
        {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            toggles = shared_.toggles;
            target_detected = shared_.target_found;
            target_output_allowed = shared_.detection_dampening_ready;
            const bool engaged = toggles.mode != 0 && isLeftHoldEngageSatisfied(
                toggles.left_hold_engage, runtime.left_hold_engage_button,
                toggles.left_pressed, toggles.right_pressed, toggles.x1_pressed);
            virtual_recoil_target_active = recoilTrackingOwnsOutput(
                runtime, target_detected && target_output_allowed, engaged);
            pending_recoil = shared_.pending_recoil;
            recoil_state = shared_.recoil;
            if (!virtual_recoil_target_active) {
                shared_.pending_recoil = {};
            }
        }
        const bool target_command_allowed = target_detected && target_output_allowed;
        const bool advanced_recoil_pending = !virtual_recoil_target_active && (pending_recoil.dx != 0 || pending_recoil.dy != 0);
        double detected_refresh_hz = primary_refresh_hz;
        DisplayRateServoState servo{};
        {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            if (shared_.display_refresh_hz > 0.0) detected_refresh_hz = shared_.display_refresh_hz;
            servo = shared_.display_rate_servo;
        }
        const double target_send_hz = effectiveDisplayRateServoHz(runtime, detected_refresh_hz);
        const bool target_engage_active = (toggles.mode != 0)
            && isLeftHoldEngageSatisfied(toggles.left_hold_engage,runtime.left_hold_engage_button,
                toggles.left_pressed,toggles.right_pressed,toggles.x1_pressed);
        const bool sigma_drift_active = !calibratedControlActive(runtime) && runtime.tracking_strategy == TrackingStrategy::PredictivePid
            && runtime.pid_enable && runtime.predictive_pid_human_motion_enable;
        const bool target_scheduler_active = runtime.display_rate_servo_enable && !sigma_drift_active
            && target_command_allowed && target_engage_active;
        const auto command_wait_start = SteadyClock::now();
        const auto command_wait_deadline = aim_scheduler.deadline(
            command_wait_start,target_scheduler_active,kControlCommandWait);
        std::optional<CommandPacket> incoming_cmd = command_slot_.wait_take_until(command_wait_deadline);
        const auto command_wake_tick = SteadyClock::now();
        const auto command_wake_system = SystemClock::now();
        auto schedule = aim_scheduler.step(command_wake_tick,command_wake_system,
            std::move(incoming_cmd),servo,runtime,target_send_hz,target_command_allowed,target_engage_active);
        if (schedule.budget_due || !target_scheduler_active) {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            shared_.calibrated_human_curve_active = schedule.human_reference.active;
            shared_.calibrated_human_offset_x = static_cast<float>(schedule.human_reference.x);
            shared_.calibrated_human_offset_y = static_cast<float>(schedule.human_reference.y);
            shared_.calibrated_human_progress = static_cast<float>(schedule.human_reference.progress);
        }
        std::optional<CommandPacket> cmd = std::move(schedule.command);
        const bool deferred_target_command=schedule.deferred;
        if (perf_) {
            if (schedule.budget_due) recordAimSchedulerPerf(*perf_,true,false,false,false,false,false);
            if (schedule.queued) recordAimSchedulerPerf(*perf_,false,false,false,true,false,false);
            if (schedule.fresh) recordAimSchedulerPerf(*perf_,false,true,false,false,false,false);
            if (schedule.servo) recordAimSchedulerPerf(*perf_,false,false,true,false,false,false);
            if (schedule.zero_servo) recordAimSchedulerPerf(*perf_,false,false,false,false,false,true);
            if (schedule.timed_out_pending || schedule.rejected_prediction) {
                const auto& expired=schedule.timed_out_pending?*schedule.timed_out_pending:*schedule.rejected_prediction;
                recordControlPerf(*perf_,controlPerfKind(expired),
                    secondsSince(expired.cmd_generated,command_wake_tick),false,0.0,true,false,
                    expired.frame_ready==SteadyClock::time_point{} ? std::nullopt
                        : std::optional<double>(secondsSince(expired.frame_ready,command_wake_tick)),
                    expired.acquire_started==SteadyClock::time_point{} ? std::nullopt
                        : std::optional<double>(secondsSince(expired.acquire_started,command_wake_tick)),
                    std::nullopt,std::nullopt);
            }
        }
        const bool legacy_recoil_enabled = legacyRecoilEnabled(runtime);
        const bool recoil_trigger_pressed = toggles.left_pressed || toggles.x1_pressed;
        const bool tracking_legacy_recoil = calibratedLegacyRecoilEnabled(runtime)
            && target_command_allowed && target_engage_active;
        if (!cmd.has_value()) {
            if (advanced_recoil_pending) {
                cmd = CommandPacket{
                    .dx = 0,
                    .dy = 0,
                    .cmd_generated = command_wake_tick,
                    .generated_at = command_wake_system,
                    .frame_time = command_wake_system,
                    .capture_time = command_wake_system,
                    .target_detected = false,
                    .synthetic_recoil = true,
                    .trigger_fire = false,
                };
            } else {
                const bool mode_ok = runtime.recoil_tune_fallback_ignore_mode_check || (toggles.mode != 0);
                const bool target_ok = shouldAllowRecoilFallbackCommand(runtime, target_command_allowed);
                const bool engage_ok = isLeftHoldEngageSatisfied(
                    toggles.left_hold_engage,
                    runtime.left_hold_engage_button,
                    toggles.left_pressed,
                    toggles.right_pressed,
                    toggles.x1_pressed);
                if ((tracking_legacy_recoil || (legacy_recoil_enabled && toggles.recoil_tune_fallback && target_ok))
                    && recoil_trigger_pressed && mode_ok && engage_ok) {
                    cmd = CommandPacket{
                        .dx = 0,
                        .dy = 0,
                        .cmd_generated = command_wake_tick,
                        .generated_at = command_wake_system,
                        .frame_time = command_wake_system,
                        .capture_time = command_wake_system,
                        .target_detected = target_ok || tracking_legacy_recoil,
                        .synthetic_recoil = true,
                        .trigger_fire = false,
                    };
                } else if (deferred_target_command) {
                    std::this_thread::sleep_for(kControlIdleSleep);
                    continue;
                } else {
                    {
                        std::lock_guard<std::mutex> lock(shared_.mutex);
                        decayEgoMotionStateLocked(shared_);
                    }
                    std::this_thread::sleep_for(kControlIdleSleep);
                    continue;
                }
            }
        }

        if (cmd->cmd_generated != SteadyClock::time_point{} && secondsSince(cmd->cmd_generated, command_wake_tick) > kCommandTimeoutSeconds) {
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                decayEgoMotionStateLocked(shared_);
            }
            if (perf_) {
                recordControlPerf(
                    *perf_,
                    controlPerfKind(*cmd),
                    secondsSince(cmd->cmd_generated, command_wake_tick),
                    false,
                    0.0,
                    true,
                    false,
                    cmd->frame_ready == SteadyClock::time_point{} ? std::nullopt : std::optional<double>(secondsSince(cmd->frame_ready, command_wake_tick)),
                    cmd->acquire_started == SteadyClock::time_point{} ? std::nullopt : std::optional<double>(secondsSince(cmd->acquire_started, command_wake_tick)),
                    std::nullopt,
                    std::nullopt);
            }
            continue;
        }

        if (isTargetAimCommand(*cmd) && !target_command_allowed) {
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                decayEgoMotionStateLocked(shared_);
            }
            if (perf_) {
                recordControlPerf(
                    *perf_,
                    controlPerfKind(*cmd),
                    cmd->cmd_generated == SteadyClock::time_point{} ? 0.0 : secondsSince(cmd->cmd_generated, command_wake_tick),
                    false,
                    0.0,
                    false,
                    true,
                    cmd->frame_ready == SteadyClock::time_point{} ? std::nullopt : std::optional<double>(secondsSince(cmd->frame_ready, command_wake_tick)),
                    cmd->acquire_started == SteadyClock::time_point{} ? std::nullopt : std::optional<double>(secondsSince(cmd->acquire_started, command_wake_tick)),
                    std::nullopt,
                    std::nullopt);
            }
            continue;
        }

        const bool engage_active = cmd->synthetic_recoil
            || (toggles.mode != 0 && isLeftHoldEngageSatisfied(
                toggles.left_hold_engage,
                runtime.left_hold_engage_button,
                toggles.left_pressed,
                toggles.right_pressed,
                toggles.x1_pressed));
        const bool trigger_enabled = isTriggerbotMonitorActive(
            triggerbot_config,
            toggles.mode != 0,
            toggles.left_pressed);
        const bool trigger_fire = trigger_enabled && target_command_allowed && cmd->trigger_fire;
        if (!(engage_active || trigger_fire)) {
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                decayEgoMotionStateLocked(shared_);
            }
            if (perf_) {
                recordControlPerf(
                    *perf_,
                    controlPerfKind(*cmd),
                    cmd->cmd_generated == SteadyClock::time_point{} ? 0.0 : secondsSince(cmd->cmd_generated, command_wake_tick),
                    false,
                    0.0,
                    false,
                    true,
                    cmd->frame_ready == SteadyClock::time_point{} ? std::nullopt : std::optional<double>(secondsSince(cmd->frame_ready, command_wake_tick)),
                    cmd->acquire_started == SteadyClock::time_point{} ? std::nullopt : std::optional<double>(secondsSince(cmd->acquire_started, command_wake_tick)),
                    std::nullopt,
                    std::nullopt);
            }
            continue;
        }

        if (!commandFreshAt(*cmd,SteadyClock::now(),runtime.command_max_observation_age_ms)) continue;
        int dx = cmd->dx;
        int dy = cmd->dy;
        const bool trigger_will_click = trigger_fire
            && !recoil_trigger_pressed
            && (last_trigger_click == SystemClock::time_point{}
                || secondsSince(last_trigger_click, system_now) >= triggerbot_config.click_cooldown_s);

        const int recoil_step = legacy_recoil_output.step(runtime, virtual_recoil_target_active,
            cmd->target_detected, recoil_trigger_pressed, trigger_will_click, SteadyClock::now(), tracking_legacy_recoil);
        const auto combined = mixRecoilOutput(runtime, dx, dy,
            advanced_recoil_pending ? pending_recoil.dx : 0,
            recoil_step + (advanced_recoil_pending ? pending_recoil.dy : 0));
        dx = combined.dx;
        dy = combined.dy;
        const int applied_advanced_dx = advanced_recoil_pending ? combined.recoil_dx : 0;
        const int applied_advanced_dy = advanced_recoil_pending ? combined.recoil_dy : 0;

        bool movement_sent = false;
        const auto send_start = SteadyClock::now();
        if (!commandFreshAt(*cmd,send_start,runtime.command_max_observation_age_ms)) continue;
        if (dx != 0 || dy != 0) {
            movement_sent = input_sender_->sendRelative(dx, dy);
            if (movement_sent && runtime.debug_overlay_enable && debug_overlay_) {
                debug_overlay_->noteMovement(dx, dy);
            }
        }
        bool trigger_sent = false;
        if (trigger_will_click) {
            trigger_sent = input_sender_->clickLeft(triggerbot_config.click_hold_s);
            // Always advance the cooldown clock, even on failure. Otherwise a
            // sender that keeps failing (blocked SendInput, disconnected serial,
            // etc.) gets retried with no pacing at all: trigger_will_click stays
            // true and this loop spins clickLeft() as fast as it can run, which
            // also starves hotkey polling on this same thread.
            last_trigger_click = SystemClock::now();
        }
        {
            const InputSenderStatus sender_status = input_sender_->status();
            std::lock_guard<std::mutex> lock(shared_.mutex);
            shared_.mouse_output_method = mouseOutputMethodName(sender_status.method);
            shared_.mouse_output_status = inputSenderStateName(sender_status.state);
            shared_.serial_mouse_connected = sender_status.serial_connected;
            shared_.serial_mouse_error = sender_status.error;
        }
        const auto send_end_tick = SteadyClock::now();
        const double send_elapsed = secondsSince(send_start, send_end_tick);

        if (advanced_recoil_pending) {
            const bool recoil_applied = movement_sent && (applied_advanced_dx != 0 || applied_advanced_dy != 0);
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                shared_.recoil.last_applied_dx = recoil_applied ? applied_advanced_dx : 0;
                shared_.recoil.last_applied_dy = recoil_applied ? applied_advanced_dy : 0;
                if (recoil_applied) {
                    shared_.recoil.last_applied_shot_index = recoil_state.shot_index;
                    ++shared_.recoil.apply_count;
                }
            }
            if (config_.debug_log) {
                std::cout << "[recoil] Advanced profile="
                          << (recoil_state.selected_profile_name.empty() ? recoil_state.selected_profile_id : recoil_state.selected_profile_name)
                          << " shot=" << recoil_state.shot_index << "/" << recoil_state.shot_count
                          << " scheduled=(" << pending_recoil.dx << ", " << pending_recoil.dy << ")"
                          << " applied=(" << (recoil_applied ? applied_advanced_dx : 0) << ", " << (recoil_applied ? applied_advanced_dy : 0) << ")"
                          << " path=direct_fallback"
                          << " send=" << (movement_sent ? "OK" : "SKIP")
                          << " F7=" << (toggles.recoil_tune_fallback ? "ON" : "OFF")
                          << " ignore_mode=" << (runtime.recoil_tune_fallback_ignore_mode_check ? "ON" : "OFF")
                          << " mode=" << (toggles.mode != 0 ? "ACTIVE" : "OFF")
                          << " F6=" << (toggles.left_hold_engage ? "ON" : "OFF")
                          << " trigger=" << (recoil_trigger_pressed ? "DOWN" : "UP")
                          << " left=" << (toggles.left_pressed ? "DOWN" : "UP")
                          << " x1=" << (toggles.x1_pressed ? "DOWN" : "UP")
                          << "\n";
            }
        }

        if (dx == 0 && dy == 0 && !trigger_sent) {
            {
                std::lock_guard<std::mutex> lock(shared_.mutex);
                noteCommandDeliveryLocked(shared_,CommandDelivery{.command=*cmd,
                    .completed_at=send_end_tick, .recoil_dx=combined.recoil_dx, .recoil_dy=combined.recoil_dy});
            }
            if (perf_ && isTargetAimCommand(*cmd)) {
                recordAimSchedulerPerf(*perf_, false, false, false, false, true, false);
            }
            if (perf_) {
                recordControlPerf(
                    *perf_,
                    controlPerfKind(*cmd),
                    cmd->cmd_generated == SteadyClock::time_point{} ? 0.0 : secondsSince(cmd->cmd_generated, command_wake_tick),
                    false,
                    0.0,
                    false,
                    false,
                    cmd->frame_ready == SteadyClock::time_point{} ? std::nullopt : std::optional<double>(secondsSince(cmd->frame_ready, command_wake_tick)),
                    cmd->acquire_started == SteadyClock::time_point{} ? std::nullopt : std::optional<double>(secondsSince(cmd->acquire_started, command_wake_tick)),
                    std::nullopt,
                    std::nullopt);
            }
            continue;
        }

        if ((dx != 0 || dy != 0) && movement_sent) {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            noteCommandDeliveryLocked(shared_,CommandDelivery{.command=*cmd,.dx=dx,.dy=dy,
                .completed_at=send_end_tick,.movement_sent=true,
                .recoil_dx=combined.recoil_dx,.recoil_dy=combined.recoil_dy});
            if (cmd->target_detected && !cmd->synthetic_recoil) {
                last_target_send_tick = send_end_tick;
            }
        } else if (!trigger_sent) {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            decayEgoMotionStateLocked(shared_);
        }

        if (movement_sent || trigger_sent) {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            shared_.aim_dx = dx;
            shared_.aim_dy = dy;
        }
        if (perf_) {
            const bool sent_ok = movement_sent || trigger_sent;
            recordControlPerf(
                *perf_,
                controlPerfKind(*cmd),
                cmd->cmd_generated == SteadyClock::time_point{} ? 0.0 : secondsSince(cmd->cmd_generated, command_wake_tick),
                sent_ok,
                sent_ok ? send_elapsed : 0.0,
                false,
                false,
                cmd->frame_ready == SteadyClock::time_point{} ? std::nullopt : std::optional<double>(secondsSince(cmd->frame_ready, command_wake_tick)),
                cmd->acquire_started == SteadyClock::time_point{} ? std::nullopt : std::optional<double>(secondsSince(cmd->acquire_started, command_wake_tick)),
                sent_ok && cmd->frame_ready != SteadyClock::time_point{} ? std::optional<double>(secondsSince(cmd->frame_ready, send_end_tick)) : std::nullopt,
                sent_ok && cmd->acquire_started != SteadyClock::time_point{} ? std::optional<double>(secondsSince(cmd->acquire_started, send_end_tick)) : std::nullopt);
        }
    }
}

void DeltaApp::sideButtonKeySequenceLoop() {
    Win32HotkeySource hotkeys;
    InputSnapshot previous{};
    SteadyClock::time_point last_toggle{};

    for (;;) {
        {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            if (!shared_.running) {
                break;
            }
        }

        const auto steady_now = SteadyClock::now();
        const InputSnapshot snapshot = hotkeys.poll();
        const RuntimeConfig runtime = runtime_store_.snapshot();
        bool sequence_enabled = false;
        bool toggle_changed = false;

        {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            if (risingEdge(snapshot.f5_pressed, previous.f5_pressed) && (steady_now - last_toggle) >= kToggleCooldown) {
                shared_.side_button_key_sequence_enabled = !shared_.side_button_key_sequence_enabled;
                last_toggle = steady_now;
                toggle_changed = true;
            }
            sequence_enabled = shared_.side_button_key_sequence_enabled;
        }

        if (toggle_changed) {
            if (config_.debug_log) {
                std::cout << "[control] SideButtonKeySequenceRClickLClick31: " << (sequence_enabled ? "ON" : "OFF") << "\n";
            }
            playToggleBeep(sequence_enabled ? 1700 : 950);
        }

        if (!sequence_enabled || !snapshot.x1_pressed) {
            previous = snapshot;
            std::this_thread::sleep_for(kSideButtonKeySequenceIdleSleep);
            continue;
        }

        const double key3_press_time_ms = std::max(0.0, runtime.side_button_key_sequence_key3_press_time_ms);
        const double key1_press_time_ms = std::max(0.0, runtime.side_button_key_sequence_key1_press_time_ms);
        const double right_click_hold_ms = std::max(0.0, runtime.side_button_key_sequence_right_click_hold_ms);
        const double left_click_hold_ms = std::max(0.0, runtime.side_button_key_sequence_left_click_hold_ms);
        const double loop_delay_ms = std::max(0.0, runtime.side_button_key_sequence_loop_delay_ms);

        const bool sent_right_click = !runtime.side_button_key_sequence_use_right_click
            || sendRightClickTap(static_cast<double>(right_click_hold_ms) / 1000.0);
        const bool sent_left_click = !runtime.side_button_key_sequence_use_left_click
            || sendLeftClickTap(static_cast<double>(left_click_hold_ms) / 1000.0);
        const bool sent_three = !runtime.side_button_key_sequence_use_key3
            || sendVirtualKeyTap(static_cast<std::uint16_t>('3'), key3_press_time_ms);
        const bool sent_one = !runtime.side_button_key_sequence_use_key1
            || sendVirtualKeyTap(static_cast<std::uint16_t>('1'), key1_press_time_ms);
        if (config_.debug_log && (!sent_three || !sent_one || !sent_right_click || !sent_left_click)) {
            std::cerr << "[control] SideButtonKeySequenceRClickLClick31 send failed.\n";
        }

        previous = snapshot;
        if (loop_delay_ms > 0.0) {
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(loop_delay_ms));
        }
    }
}

void DeltaApp::perfLoop() {
    if (!perf_) {
        return;
    }

    for (;;) {
        {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            if (!shared_.running) {
                break;
            }
        }
        std::this_thread::sleep_for(kPerfLoopSleep);

        const std::optional<PerfLogSnapshot> snapshot = takePerfSnapshot(*perf_, kPerfLogIntervalSeconds);
        if (!snapshot.has_value()) {
            continue;
        }

        ToggleState toggles{};
        float predictive_pid_latency_ms = 0.0F;
        float predictive_pid_horizon_ms = 0.0F;
        {
            std::lock_guard<std::mutex> lock(shared_.mutex);
            toggles = shared_.toggles;
            predictive_pid_latency_ms = shared_.predictive_pid_latency_ms;
            predictive_pid_horizon_ms = shared_.predictive_pid_horizon_ms;
        }
        const RuntimeConfig runtime = runtime_store_.snapshot();
        const bool perf_engaged = (toggles.mode != 0)
            && isLeftHoldEngageSatisfied(
                toggles.left_hold_engage,
                runtime.left_hold_engage_button,
                toggles.left_pressed,
                toggles.right_pressed,
                toggles.x1_pressed);
        if (!kPerfLogWhenModeOff && !perf_engaged) {
            continue;
        }
        if (snapshot->infer_found == 0) {
            continue;
        }

        const double predictive_pid_latency_frames = (static_cast<double>(predictive_pid_latency_ms) / 1000.0)
            * snapshot->fresh_capture_fps;

        std::cout << std::fixed << std::setprecision(2)
                  << "[PERF] "
                  << "cap=" << snapshot->cap_fps << "fps fresh=" << snapshot->fresh_capture_fps
                  << "fps grab=" << snapshot->cap_grab_ms
                  << "ms acq/d3d/sync/cuda/cpu=" << snapshot->cap_acquire_ms
                  << "/" << snapshot->cap_d3d_copy_ms
                  << "/" << snapshot->cap_d3d_sync_ms
                  << "/" << snapshot->cap_cuda_copy_ms
                  << "/" << snapshot->cap_cpu_copy_ms
                  << "ms cached=" << (snapshot->cap_cached_rate * 100.0)
                  << "%@" << snapshot->cap_cached_reuse_ms << "ms none=" << snapshot->cap_none
                  << " skipCached=" << snapshot->cap_cached_skipped
                  << " presentHz=" << snapshot->cap_present_hz
                  << " outHz=" << snapshot->cap_output_refresh_hz
                  << " timeoutHz=" << snapshot->cap_timeout_hz
                  << " pointerOnlyHz=" << snapshot->cap_pointer_only_hz
                  << " accum=" << snapshot->cap_accum_frames_avg << "/" << snapshot->cap_accum_frames_max
                  << " coalesced=" << (snapshot->cap_rects_coalesced_rate * 100.0) << "%"
                  << " | inf=" << snapshot->infer_fps << "fps loop=" << snapshot->infer_loop_ms << "ms age="
                  << snapshot->infer_age_ms << "/" << snapshot->infer_age_max_ms << "ms stale=" << snapshot->infer_stale
                  << " lock=" << (snapshot->infer_lock_rate * 100.0) << "% | app(sel/trk/pred/pid/sync/prev/q)="
                  << snapshot->infer_select_ms
                  << "/" << snapshot->infer_tracker_update_ms
                  << "/" << snapshot->infer_aim_predict_ms
                  << "/" << snapshot->infer_aim_pid_ms
                  << "/" << snapshot->infer_aim_sync_ms
                  << "/" << snapshot->infer_preview_ms
                  << "/" << snapshot->infer_queue_ms << "ms";
        if (snapshot->infer_backend_samples > 0) {
            std::cout << " onnx(pre/exec/post)="
                      << snapshot->infer_backend_pre_ms << "/"
                      << snapshot->infer_backend_exec_ms << "/"
                      << snapshot->infer_backend_post_ms << "ms";
        }
        std::cout << " | kalman(on/resid/maxResid/predAge/drop/snap)="
                  << (runtime.kalman_prediction_enable ? 1 : 0)
                  << "/" << snapshot->kalman_residual_px
                  << "/" << snapshot->kalman_max_residual_px
                  << "/" << snapshot->kalman_prediction_age_ms
                  << "/" << snapshot->kalman_predicted_only
                  << "/" << snapshot->kalman_snap
                  << " | totalCtl=" << snapshot->control_send_hz
                  << "Hz freshCtl=" << snapshot->control_fresh_hz
                  << "Hz servoCtl=" << snapshot->control_servo_hz
                  << "Hz send=" << snapshot->control_send_ms
                  << "ms cmdAge=" << snapshot->control_cmd_age_ms
                  << "ms sched(due/fresh/servo/def/zero/servo0)=" << snapshot->control_aim_due_hz
                  << "/" << snapshot->control_aim_fresh_budget_hz
                  << "/" << snapshot->control_aim_servo_budget_hz
                  << "/" << snapshot->control_aim_fresh_deferred_hz
                  << "/" << snapshot->control_aim_zero_hz
                  << "/" << snapshot->control_servo_zero_hz
                  << "Hz"
                  << " e2e(all/fresh/servo)=" << snapshot->control_total_latency_ms
                  << "/" << snapshot->control_fresh_latency_ms
                  << "/" << snapshot->control_servo_latency_ms
                  << "ms e2eIn(all/fresh/servo)=" << snapshot->control_total_apply_latency_ms
                  << "/" << snapshot->control_fresh_apply_latency_ms
                  << "/" << snapshot->control_servo_apply_latency_ms
                  << "ms e2eFull(all/fresh/servo)=" << snapshot->control_total_latency_full_ms
                  << "/" << snapshot->control_fresh_latency_full_ms
                  << "/" << snapshot->control_servo_latency_full_ms
                  << "ms e2eFullIn(all/fresh/servo)=" << snapshot->control_total_apply_latency_full_ms
                  << "/" << snapshot->control_fresh_apply_latency_full_ms
                  << "/" << snapshot->control_servo_apply_latency_full_ms
                  << "ms drop(stale/mode)=" << snapshot->control_stale_drop
                  << "/" << snapshot->control_mode_drop
                  << " aimPipe=" << snapshot->infer_cmd_ms
                  << "ms predLat=" << predictive_pid_latency_ms
                  << "ms predHorizon=" << predictive_pid_horizon_ms
                  << "ms predFrames=" << predictive_pid_latency_frames << "\n";
        std::cout.unsetf(std::ios::floatfield);
    }
}

}  // namespace delta
