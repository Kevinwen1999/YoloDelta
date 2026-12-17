#include "delta/frontend.hpp"
#include "delta/capture_focus.hpp"
#include "delta/recoil.hpp"

#include <array>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <tuple>

#include <nlohmann/json.hpp>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#endif

namespace delta {

namespace {

using json = nlohmann::json;

std::string jsonEscape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const char c : text) {
        switch (c) {
        case '\\': out += "\\\\"; break;
        case '"': out += "\\\""; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default: out += c; break;
        }
    }
    return out;
}

const char* engageButtonName(const LeftHoldEngageButton button) {
    switch (button) {
    case LeftHoldEngageButton::Left: return "leftkey";
    case LeftHoldEngageButton::X1: return "x1";
    case LeftHoldEngageButton::Both: return "both";
    case LeftHoldEngageButton::Right:
    default: return "rightkey";
    }
}

LeftHoldEngageButton parseEngageButton(const std::string& value) {
    if (value == "leftkey") return LeftHoldEngageButton::Left;
    if (value == "x1") return LeftHoldEngageButton::X1;
    if (value == "both") return LeftHoldEngageButton::Both;
    return LeftHoldEngageButton::Right;
}

bool parseBoolLiteral(const std::string& value) {
    return value == "true" || value == "1" || value == "TRUE";
}

bool pathMatches(std::string_view path, std::string_view route) {
    if (path == route) {
        return true;
    }
    if (const size_t scheme = path.find("://"); scheme != std::string_view::npos) {
        const size_t first_slash = path.find('/', scheme + 3);
        if (first_slash != std::string_view::npos) {
            return pathMatches(path.substr(first_slash), route);
        }
    }
    if (path.size() > route.size() && path.substr(0, route.size()) == route) {
        const char next = path[route.size()];
        return next == '?' || next == '#';
    }
    return false;
}

bool rootPathMatches(std::string_view path) {
    if (path == "/") {
        return true;
    }
    if (const size_t scheme = path.find("://"); scheme != std::string_view::npos) {
        const size_t first_slash = path.find('/', scheme + 3);
        return first_slash == std::string_view::npos || path.substr(first_slash) == "/";
    }
    return false;
}

std::optional<std::string> extractJsonString(const std::string& body, const char* key) {
    const std::regex pattern(std::string("\"") + key + "\"\\s*:\\s*\"([^\"]*)\"", std::regex::icase);
    std::smatch match;
    if (std::regex_search(body, match, pattern) && match.size() > 1) {
        return match[1].str();
    }
    return std::nullopt;
}

std::optional<double> extractJsonNumber(const std::string& body, const char* key) {
    const std::regex pattern(
        std::string("\"") + key + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)",
        std::regex::icase);
    std::smatch match;
    if (std::regex_search(body, match, pattern) && match.size() > 1) {
        return std::stod(match[1].str());
    }
    return std::nullopt;
}

std::optional<bool> extractJsonBool(const std::string& body, const char* key) {
    const std::regex pattern(std::string("\"") + key + "\"\\s*:\\s*(true|false|1|0)", std::regex::icase);
    std::smatch match;
    if (std::regex_search(body, match, pattern) && match.size() > 1) {
        return parseBoolLiteral(match[1].str());
    }
    return std::nullopt;
}

json buildRecoilProfilesJson(const StaticConfig& config) {
    json profiles = json::array();
    for (const auto& profile : listRecoilProfiles(config)) {
        profiles.push_back(json{
            {"id", profile.id},
            {"name", profile.name},
            {"updated_at", profile.updated_at},
            {"shot_count", profile.shot_count},
            {"scale_factor", profile.scale_factor},
            {"horizontal_scale_factor", profile.horizontal_scale_factor},
            {"fire_interval_ms", profile.fire_interval_ms},
            {"valid", profile.valid},
            {"error", profile.error},
        });
    }
    return profiles;
}

json buildRecoilConfigJson(const RuntimeConfig& cfg) {
    return json{
        {"recoil_mode", recoilModeName(cfg.recoil_mode)},
        {"legacy_recoil_output_enable", cfg.legacy_recoil_output_enable},
        {"selected_recoil_profile_id", cfg.selected_recoil_profile_id},
        {"recoil_virtual_aim_offset_enable", cfg.recoil_virtual_aim_offset_enable},
        {"recoil_fallback_with_target_enable", cfg.recoil_fallback_with_target_enable},
    };
}

json buildRecoilStatusObject(const RuntimeConfig& cfg, const SharedState& shared_state) {
    std::lock_guard<std::mutex> lock(shared_state.mutex);
    return json{
        {"recoil_mode", recoilModeName(shared_state.recoil.mode)},
        {"legacy_recoil_output_enable", cfg.legacy_recoil_output_enable},
        {"recoil_virtual_aim_offset_enable", cfg.recoil_virtual_aim_offset_enable},
        {"recoil_fallback_with_target_enable", cfg.recoil_fallback_with_target_enable},
        {"recoil_enabled", shared_state.recoil.enabled},
        {"recoil_ignore_mode_check", shared_state.recoil.ignore_mode_check},
        {"recoil_mode_active", shared_state.recoil.mode_active},
        {"recoil_hold_engage_toggle", shared_state.recoil.hold_engage_toggle},
        {"recoil_left_pressed", shared_state.recoil.left_pressed},
        {"recoil_x1_pressed", shared_state.recoil.x1_pressed},
        {"recoil_trigger_pressed", shared_state.recoil.trigger_pressed},
        {"recoil_spray_active", shared_state.recoil.spray_active},
        {"selected_profile_id", shared_state.recoil.selected_profile_id},
        {"selected_profile_name", shared_state.recoil.selected_profile_name},
        {"recoil_profile_loaded", shared_state.recoil.profile_loaded},
        {"recoil_shot_index", shared_state.recoil.shot_index},
        {"recoil_shot_count", shared_state.recoil.shot_count},
        {"recoil_scale_factor", shared_state.recoil.scale_factor},
        {"recoil_horizontal_scale_factor", shared_state.recoil.horizontal_scale_factor},
        {"recoil_fire_interval_ms", shared_state.recoil.fire_interval_ms},
        {"recoil_scheduled_dx", shared_state.recoil.scheduled_dx},
        {"recoil_scheduled_dy", shared_state.recoil.scheduled_dy},
        {"recoil_last_applied_dx", shared_state.recoil.last_applied_dx},
        {"recoil_last_applied_dy", shared_state.recoil.last_applied_dy},
        {"recoil_last_applied_shot_index", shared_state.recoil.last_applied_shot_index},
        {"recoil_apply_count", shared_state.recoil.apply_count},
        {"recoil_virtual_active", shared_state.recoil_virtual_active},
        {"recoil_virtual_dx", shared_state.recoil_virtual_dx},
        {"recoil_virtual_dy", shared_state.recoil_virtual_dy},
        {"recoil_virtual_apply_count", shared_state.recoil_virtual_apply_count},
        {"recoil_debug_state", shared_state.recoil.debug_state},
        {"recoil_error", shared_state.recoil.error},
    };
}

std::string buildRecoilPayload(const StaticConfig& config, RuntimeConfigStore& store, SharedState& shared_state) {
    const RuntimeConfig cfg = store.snapshot();
    json payload{
        {"config", buildRecoilConfigJson(cfg)},
        {"status", buildRecoilStatusObject(cfg, shared_state)},
        {"profiles", buildRecoilProfilesJson(config)},
    };
    return payload.dump();
}

std::string buildRecoilProfilesPayload(const StaticConfig& config) {
    return json{{"profiles", buildRecoilProfilesJson(config)}}.dump();
}

bool applyRecoilPatch(const std::string& body, RuntimeConfig& cfg, std::string& error) {
    error.clear();
    json payload = json::parse(body, nullptr, false);
    if (payload.is_discarded() || !payload.is_object()) {
        error = "Request body must be a JSON object.";
        return false;
    }

    if (const auto it = payload.find("recoil_mode"); it != payload.end()) {
        if (!it->is_string()) {
            error = "recoil_mode must be a string.";
            return false;
        }
        cfg.recoil_mode = parseRecoilMode(it->get<std::string>());
    }
    if (const auto it = payload.find("selected_recoil_profile_id"); it != payload.end()) {
        if (!it->is_string()) {
            error = "selected_recoil_profile_id must be a string.";
            return false;
        }
        cfg.selected_recoil_profile_id = it->get<std::string>();
    }
    if (const auto it = payload.find("legacy_recoil_output_enable"); it != payload.end()) {
        if (!it->is_boolean()) {
            error = "legacy_recoil_output_enable must be a bool.";
            return false;
        }
        cfg.legacy_recoil_output_enable = it->get<bool>();
    }
    if (const auto it = payload.find("recoil_virtual_aim_offset_enable"); it != payload.end()) {
        if (!it->is_boolean()) {
            error = "recoil_virtual_aim_offset_enable must be a bool.";
            return false;
        }
        cfg.recoil_virtual_aim_offset_enable = it->get<bool>();
    }
    if (const auto it = payload.find("recoil_fallback_with_target_enable"); it != payload.end()) {
        if (!it->is_boolean()) {
            error = "recoil_fallback_with_target_enable must be a bool.";
            return false;
        }
        cfg.recoil_fallback_with_target_enable = it->get<bool>();
    }
    return true;
}

std::string buildConfigJson(const RuntimeConfig& cfg, const std::uint64_t version, const std::uint64_t reset_token) {
    std::ostringstream oss;
    oss << "{"
        << "\"pid_enable\":" << (cfg.pid_enable ? "true" : "false") << ","
        << "\"tracking_enabled\":" << (cfg.tracking_enabled ? "true" : "false") << ","
        << "\"debug_preview_enable\":" << (cfg.debug_preview_enable ? "true" : "false") << ","
        << "\"debug_overlay_enable\":" << (cfg.debug_overlay_enable ? "true" : "false") << ","
        << "\"aim_mode\":\"" << aimModeName(cfg.aim_mode) << "\","
        << "\"capture_cached_timeout_ms\":" << cfg.capture_cached_timeout_ms << ","
        << "\"async_gpu_capture_fresh_only_enable\":" << (cfg.async_gpu_capture_fresh_only_enable ? "true" : "false") << ","
        << "\"tensorrt_inline_fresh_only_enable\":" << (cfg.tensorrt_inline_fresh_only_enable ? "true" : "false") << ","
        << "\"capture_freeze_to_center_enable\":" << (cfg.capture_freeze_to_center_enable ? "true" : "false") << ","
        << "\"third_person_mode_enable\":" << (cfg.third_person_mode_enable ? "true" : "false") << ","
        << "\"third_person_offset_x_px\":" << cfg.third_person_offset_x_px << ","
        << "\"third_person_offset_y_px\":" << cfg.third_person_offset_y_px << ","
        << "\"adaptive_capture_crop_enable\":" << (cfg.adaptive_capture_crop_enable ? "true" : "false") << ","
        << "\"adaptive_capture_crop_min_size\":" << cfg.adaptive_capture_crop_min_size << ","
        << "\"adaptive_capture_crop_search_size\":" << cfg.adaptive_capture_crop_search_size << ","
        << "\"adaptive_capture_crop_max_size\":" << cfg.adaptive_capture_crop_max_size << ","
        << "\"adaptive_capture_crop_target_box_input_px\":" << cfg.adaptive_capture_crop_target_box_input_px << ","
        << "\"adaptive_capture_crop_smoothing_alpha\":" << cfg.adaptive_capture_crop_smoothing_alpha << ","
        << "\"adaptive_capture_crop_edge_margin_ratio\":" << cfg.adaptive_capture_crop_edge_margin_ratio << ","
        << "\"adaptive_capture_crop_step_px\":" << cfg.adaptive_capture_crop_step_px << ","
        << "\"display_rate_servo_enable\":" << (cfg.display_rate_servo_enable ? "true" : "false") << ","
        << "\"display_rate_servo_hz\":" << cfg.display_rate_servo_hz << ","
        << "\"display_rate_servo_max_target_age_ms\":" << cfg.display_rate_servo_max_target_age_ms << ","
        << "\"detection_dampening_enable\":" << (cfg.detection_dampening_enable ? "true" : "false") << ","
        << "\"motion_stability_enable\":" << (cfg.motion_stability_enable ? "true" : "false") << ","
        << "\"motion_identity_enable\":" << (cfg.motion_identity_enable ? "true" : "false") << ","
        << "\"motion_max_speed_px_s\":" << cfg.motion_max_speed_px_s << ","
        << "\"motion_residual_scale\":" << cfg.motion_residual_scale << ","
        << "\"motion_confirmation_window_ms\":" << cfg.motion_confirmation_window_ms << ","
        << "\"motion_prediction_timeout_ms\":" << cfg.motion_prediction_timeout_ms << ","
        << "\"motion_match_margin\":" << cfg.motion_match_margin << ","
        << "\"motion_prediction_max_displacement_px\":" << cfg.motion_prediction_max_displacement_px << ","
        << "\"command_max_observation_age_ms\":" << cfg.command_max_observation_age_ms << ","
        << "\"detection_dampening_stable_frames\":" << cfg.detection_dampening_stable_frames << ","
        << "\"body_y_ratio\":" << cfg.body_y_ratio << ","
        << "\"head_x_ratio\":" << cfg.head_x_ratio << ","
        << "\"head_y_ratio\":" << cfg.head_y_ratio << ","
        << "\"tracking_strategy\":\"" << trackingStrategyName(cfg.tracking_strategy) << "\","
        << "\"tracking_velocity_alpha\":" << cfg.tracking_velocity_alpha << ","
        << "\"kp\":" << cfg.kp << ","
        << "\"ki\":" << cfg.ki << ","
        << "\"kd\":" << cfg.kd << ","
        << "\"integral_limit\":" << cfg.integral_limit << ","
        << "\"anti_windup_gain\":" << cfg.anti_windup_gain << ","
        << "\"derivative_alpha\":" << cfg.derivative_alpha << ","
        << "\"output_limit\":" << cfg.output_limit << ","
        << "\"pid_settle_enable\":" << (cfg.pid_settle_enable ? "true" : "false") << ","
        << "\"pid_settle_error_px\":" << cfg.pid_settle_error_px << ","
        << "\"pid_settle_threshold_min_scale\":" << cfg.pid_settle_threshold_min_scale << ","
        << "\"pid_settle_threshold_max_scale\":" << cfg.pid_settle_threshold_max_scale << ","
        << "\"pid_settle_stable_frames\":" << cfg.pid_settle_stable_frames << ","
        << "\"pid_settle_error_delta_px\":" << cfg.pid_settle_error_delta_px << ","
        << "\"pid_settle_pre_output_scale\":" << cfg.pid_settle_pre_output_scale << ","
        << "\"legacy_pid_lock_error_px\":" << cfg.legacy_pid_lock_error_px << ","
        << "\"legacy_pid_speed_multiplier\":" << cfg.legacy_pid_speed_multiplier << ","
        << "\"legacy_pid_threshold_min_scale\":" << cfg.legacy_pid_threshold_min_scale << ","
        << "\"legacy_pid_threshold_max_scale\":" << cfg.legacy_pid_threshold_max_scale << ","
        << "\"legacy_pid_transition_sharpness\":" << cfg.legacy_pid_transition_sharpness << ","
        << "\"legacy_pid_transition_midpoint\":" << cfg.legacy_pid_transition_midpoint << ","
        << "\"legacy_pid_stable_frames\":" << cfg.legacy_pid_stable_frames << ","
        << "\"legacy_pid_error_delta_px\":" << cfg.legacy_pid_error_delta_px << ","
        << "\"legacy_pid_prelock_scale\":" << cfg.legacy_pid_prelock_scale << ","
        << "\"predictive_pid_kp\":" << cfg.predictive_pid_kp << ","
        << "\"calibrated_control_enable\":" << (cfg.calibrated_control_enable ? "true" : "false") << ","
        << "\"calibrated_pixels_per_count_x\":" << cfg.calibrated_pixels_per_count_x << ","
        << "\"calibrated_pixels_per_count_y\":" << cfg.calibrated_pixels_per_count_y << ","
        << "\"calibrated_response_time_s\":" << cfg.calibrated_response_time_s << ","
        << "\"calibrated_response_delay_ms\":" << cfg.calibrated_response_delay_ms << ","
        << "\"calibrated_human_curve_scale\":" << cfg.calibrated_human_curve_scale << ","
        << "\"calibrated_human_duration_ms\":" << cfg.calibrated_human_duration_ms << ","
        << "\"calibrated_human_max_offset_px\":" << cfg.calibrated_human_max_offset_px << ","
        << "\"calibrated_human_fitts_enable\":" << (cfg.calibrated_human_fitts_enable ? "true" : "false") << ","
        << "\"calibrated_human_overshoot_enable\":" << (cfg.calibrated_human_overshoot_enable ? "true" : "false") << ","
        << "\"calibrated_human_drift_enable\":" << (cfg.calibrated_human_drift_enable ? "true" : "false") << ","
        << "\"calibrated_human_tremor_enable\":" << (cfg.calibrated_human_tremor_enable ? "true" : "false") << ","
        << "\"calibrated_human_noise_enable\":" << (cfg.calibrated_human_noise_enable ? "true" : "false") << ","
        << "\"predictive_pid_ki\":" << cfg.predictive_pid_ki << ","
        << "\"predictive_pid_kd\":" << cfg.predictive_pid_kd << ","
        << "\"predictive_pid_pred_weight_x\":" << cfg.predictive_pid_pred_weight_x << ","
        << "\"predictive_pid_pred_weight_y\":" << cfg.predictive_pid_pred_weight_y << ","
        << "\"predictive_pid_init_scale\":" << cfg.predictive_pid_init_scale << ","
        << "\"predictive_pid_ramp_time_s\":" << cfg.predictive_pid_ramp_time_s << ","
        << "\"predictive_pid_integral_limit\":" << cfg.predictive_pid_integral_limit << ","
        << "\"predictive_pid_derivative_limit\":" << cfg.predictive_pid_derivative_limit << ","
        << "\"predictive_pid_output_limit\":" << cfg.predictive_pid_output_limit << ","
        << "\"predictive_pid_velocity_alpha\":" << cfg.predictive_pid_velocity_alpha << ","
        << "\"predictive_pid_acceleration_alpha\":" << cfg.predictive_pid_acceleration_alpha << ","
        << "\"predictive_pid_max_velocity_px_s\":" << cfg.predictive_pid_max_velocity_px_s << ","
        << "\"predictive_pid_max_acceleration_px_s\":" << cfg.predictive_pid_max_acceleration_px_s << ","
        << "\"predictive_pid_reverse_gate_px\":" << cfg.predictive_pid_reverse_gate_px << ","
        << "\"predictive_pid_reverse_scale\":" << cfg.predictive_pid_reverse_scale << ","
        << "\"predictive_pid_prediction_error_scale\":" << cfg.predictive_pid_prediction_error_scale << ","
        << "\"predictive_pid_prediction_min_px\":" << cfg.predictive_pid_prediction_min_px << ","
        << "\"predictive_pid_prediction_max_px\":" << cfg.predictive_pid_prediction_max_px << ","
        << "\"predictive_pid_latency_comp_enable\":" << (cfg.predictive_pid_latency_comp_enable ? "true" : "false") << ","
        << "\"predictive_pid_latency_auto_enable\":" << (cfg.predictive_pid_latency_auto_enable ? "true" : "false") << ","
        << "\"predictive_pid_latency_bias_s\":" << cfg.predictive_pid_latency_bias_s << ","
        << "\"predictive_pid_latency_max_s\":" << cfg.predictive_pid_latency_max_s << ","
        << "\"predictive_pid_deadzone_enable\":" << (cfg.predictive_pid_deadzone_enable ? "true" : "false") << ","
        << "\"predictive_pid_deadzone_enter_px\":" << cfg.predictive_pid_deadzone_enter_px << ","
        << "\"predictive_pid_deadzone_exit_px\":" << cfg.predictive_pid_deadzone_exit_px << ","
        << "\"predictive_pid_deadzone_enter_ratio\":" << cfg.predictive_pid_deadzone_enter_ratio << ","
        << "\"predictive_pid_deadzone_exit_ratio\":" << cfg.predictive_pid_deadzone_exit_ratio << ","
        << "\"predictive_pid_human_motion_enable\":" << (cfg.predictive_pid_human_motion_enable ? "true" : "false") << ","
        << "\"predictive_pid_human_fitts_a_ms\":" << cfg.predictive_pid_human_fitts_a_ms << ","
        << "\"predictive_pid_human_fitts_b_ms\":" << cfg.predictive_pid_human_fitts_b_ms << ","
        << "\"predictive_pid_human_target_width_px\":" << cfg.predictive_pid_human_target_width_px << ","
        << "\"predictive_pid_human_overshoot_probability\":" << cfg.predictive_pid_human_overshoot_probability << ","
        << "\"predictive_pid_human_curvature_scale\":" << cfg.predictive_pid_human_curvature_scale << ","
        << "\"predictive_pid_human_ou_sigma\":" << cfg.predictive_pid_human_ou_sigma << ","
        << "\"predictive_pid_human_tremor_amplitude_px\":" << cfg.predictive_pid_human_tremor_amplitude_px << ","
        << "\"predictive_pid_human_signal_noise\":" << cfg.predictive_pid_human_signal_noise << ","
        << "\"predictive_pid_human_sample_interval_ms\":" << cfg.predictive_pid_human_sample_interval_ms << ","
        << "\"sticky_bias_px\":" << cfg.sticky_bias_px << ","
        << "\"target_association_enable\":" << (cfg.target_association_enable ? "true" : "false") << ","
        << "\"target_association_min_iou\":" << cfg.target_association_min_iou << ","
        << "\"target_association_max_distance_px\":" << cfg.target_association_max_distance_px << ","
        << "\"target_association_speed_distance_gain\":" << cfg.target_association_speed_distance_gain << ","
        << "\"target_association_iou_weight\":" << cfg.target_association_iou_weight << ","
        << "\"target_association_distance_weight\":" << cfg.target_association_distance_weight << ","
        << "\"target_association_confidence_weight\":" << cfg.target_association_confidence_weight << ","
        << "\"target_association_same_class_bonus\":" << cfg.target_association_same_class_bonus << ","
        << "\"target_association_locked_bonus\":" << cfg.target_association_locked_bonus << ","
        << "\"target_association_min_match_score\":" << cfg.target_association_min_match_score << ","
        << "\"target_association_lock_hold_frames\":" << cfg.target_association_lock_hold_frames << ","
        << "\"target_association_hybrid_class_switch_enable\":"
        << (cfg.target_association_hybrid_class_switch_enable ? "true" : "false") << ","
        << "\"target_association_hybrid_class_switch_distance_px\":"
        << cfg.target_association_hybrid_class_switch_distance_px << ","
        << "\"target_guard_enable\":" << (cfg.target_guard_enable ? "true" : "false") << ","
        << "\"target_guard_commit_frames\":" << cfg.target_guard_commit_frames << ","
        << "\"target_guard_hold_frames\":" << cfg.target_guard_hold_frames << ","
        << "\"target_guard_window_scale\":" << cfg.target_guard_window_scale << ","
        << "\"target_guard_min_window_px\":" << cfg.target_guard_min_window_px << ","
        << "\"target_lead_enable\":" << (cfg.target_lead_enable ? "true" : "false") << ","
        << "\"target_lead_commit_frames\":" << cfg.target_lead_commit_frames << ","
        << "\"target_lead_auto_latency_enable\":" << (cfg.target_lead_auto_latency_enable ? "true" : "false") << ","
        << "\"target_lead_max_time_s\":" << cfg.target_lead_max_time_s << ","
        << "\"target_lead_min_speed_px_s\":" << cfg.target_lead_min_speed_px_s << ","
        << "\"target_lead_max_offset_box_scale\":" << cfg.target_lead_max_offset_box_scale << ","
        << "\"target_lead_smoothing_alpha\":" << cfg.target_lead_smoothing_alpha << ","
        << "\"prediction_time\":" << cfg.prediction_time << ","
        << "\"target_max_lost_frames\":" << cfg.target_max_lost_frames << ","
        << "\"target_prediction_timeout_ms\":" << cfg.target_prediction_timeout_ms << ","
        << "\"model_conf\":" << cfg.model_conf << ","
        << "\"detection_min_conf\":" << cfg.detection_min_conf << ","
        << "\"detection_box_scale\":" << cfg.detection_box_scale << ","
        << "\"kalman_prediction_enable\":" << (cfg.kalman_prediction_enable ? "true" : "false") << ","
        << "\"kalman_process_noise\":" << cfg.kalman_process_noise << ","
        << "\"kalman_measurement_noise\":" << cfg.kalman_measurement_noise << ","
        << "\"ego_motion_comp_enable\":" << (cfg.ego_motion_comp_enable ? "true" : "false") << ","
        << "\"ego_motion_comp_gain_x\":" << cfg.ego_motion_comp_gain_x << ","
        << "\"ego_motion_comp_gain_y\":" << cfg.ego_motion_comp_gain_y << ","
        << "\"ego_motion_error_gate_enable\":" << (cfg.ego_motion_error_gate_enable ? "true" : "false") << ","
        << "\"ego_motion_error_gate_px\":" << cfg.ego_motion_error_gate_px << ","
        << "\"ego_motion_error_gate_normalize_by_box\":"
        << (cfg.ego_motion_error_gate_normalize_by_box ? "true" : "false") << ","
        << "\"ego_motion_error_gate_norm_threshold\":" << cfg.ego_motion_error_gate_norm_threshold << ","
        << "\"ego_motion_reset_on_switch\":" << (cfg.ego_motion_reset_on_switch ? "true" : "false") << ","
        << "\"recoil_mode\":\"" << recoilModeName(cfg.recoil_mode) << "\","
        << "\"selected_recoil_profile_id\":\"" << jsonEscape(cfg.selected_recoil_profile_id) << "\","
        << "\"recoil_virtual_aim_offset_enable\":" << (cfg.recoil_virtual_aim_offset_enable ? "true" : "false") << ","
        << "\"recoil_fallback_with_target_enable\":" << (cfg.recoil_fallback_with_target_enable ? "true" : "false") << ","
        << "\"triggerbot_enable\":" << (cfg.triggerbot_enable ? "true" : "false") << ","
        << "\"triggerbot_arm_scale_x\":" << cfg.triggerbot_arm_scale_x << ","
        << "\"triggerbot_arm_scale_y\":" << cfg.triggerbot_arm_scale_y << ","
        << "\"triggerbot_arm_min_x_px\":" << cfg.triggerbot_arm_min_x_px << ","
        << "\"triggerbot_arm_min_y_px\":" << cfg.triggerbot_arm_min_y_px << ","
        << "\"triggerbot_click_hold_s\":" << cfg.triggerbot_click_hold_s << ","
        << "\"triggerbot_click_cooldown_s\":" << cfg.triggerbot_click_cooldown_s << ","
        << "\"mouse_move_suppress_on_fire_enable\":" << (cfg.mouse_move_suppress_on_fire_enable ? "true" : "false") << ","
        << "\"mouse_move_suppress_on_fire_debug\":" << (cfg.mouse_move_suppress_on_fire_debug ? "true" : "false") << ","
        << "\"side_button_key_sequence_use_key3\":" << (cfg.side_button_key_sequence_use_key3 ? "true" : "false") << ","
        << "\"side_button_key_sequence_key3_press_time_ms\":" << cfg.side_button_key_sequence_key3_press_time_ms << ","
        << "\"side_button_key_sequence_use_key1\":" << (cfg.side_button_key_sequence_use_key1 ? "true" : "false") << ","
        << "\"side_button_key_sequence_key1_press_time_ms\":" << cfg.side_button_key_sequence_key1_press_time_ms << ","
        << "\"side_button_key_sequence_use_right_click\":" << (cfg.side_button_key_sequence_use_right_click ? "true" : "false") << ","
        << "\"side_button_key_sequence_right_click_hold_ms\":" << cfg.side_button_key_sequence_right_click_hold_ms << ","
        << "\"side_button_key_sequence_use_left_click\":" << (cfg.side_button_key_sequence_use_left_click ? "true" : "false") << ","
        << "\"side_button_key_sequence_left_click_hold_ms\":" << cfg.side_button_key_sequence_left_click_hold_ms << ","
        << "\"side_button_key_sequence_loop_delay_ms\":" << cfg.side_button_key_sequence_loop_delay_ms << ","
        << "\"legacy_recoil_output_enable\":" << (cfg.legacy_recoil_output_enable ? "true" : "false") << ","
        << "\"recoil_compensation_y_rate_px_s\":" << cfg.recoil_compensation_y_rate_px_s << ","
        << "\"recoil_compensation_y_px\":" << cfg.recoil_compensation_y_px << ","
        << "\"left_hold_engage_button\":\"" << engageButtonName(cfg.left_hold_engage_button) << "\","
        << "\"recoil_tune_fallback_ignore_mode_check\":"
        << (cfg.recoil_tune_fallback_ignore_mode_check ? "true" : "false") << ","
        << "\"mouse_output_method\":\"" << mouseOutputMethodName(cfg.mouse_output_method) << "\","
        << "\"serial_mouse_port\":\"" << jsonEscape(cfg.serial_mouse_port) << "\","
        << "\"serial_mouse_baud\":" << cfg.serial_mouse_baud << ","
        << "\"sendinput_gain_x\":" << cfg.sendinput_gain_x << ","
        << "\"sendinput_gain_y\":" << cfg.sendinput_gain_y << ","
        << "\"sendinput_max_step\":" << cfg.sendinput_max_step << ","
        << "\"raw_max_step_x\":" << cfg.raw_max_step_x << ","
        << "\"raw_max_step_y\":" << cfg.raw_max_step_y << ","
        << "\"version\":" << version << ","
        << "\"reset_token\":" << reset_token
        << "}";
    return oss.str();
}

std::string buildStatusJson(const RuntimeConfig& cfg, const SharedState& shared_state) {
    std::lock_guard<std::mutex> lock(shared_state.mutex);
    const ThirdPersonCaptureOffset third_person_offset = effectiveThirdPersonCaptureOffset(
        cfg,
        shared_state.toggles.right_pressed);
    const bool adaptive_capture_crop_active = isAdaptiveCaptureCropActive(
        cfg,
        shared_state.toggles.right_pressed);
    std::ostringstream oss;
    oss << "{"
        << "\"running\":" << (shared_state.running ? "true" : "false") << ","
        << "\"human_motion_mode\":\"" << (!cfg.predictive_pid_human_motion_enable ? "off" :
            !cfg.pid_enable || cfg.tracking_strategy != TrackingStrategy::PredictivePid ? "unavailable" :
            calibratedControlActive(cfg) ? "calibrated acquisition" : "SigmaDrift") << "\","
        << "\"calibrated_human_curve_active\":" << (shared_state.calibrated_human_curve_active ? "true" : "false") << ","
        << "\"calibrated_human_offset_x\":" << shared_state.calibrated_human_offset_x << ","
        << "\"calibrated_human_offset_y\":" << shared_state.calibrated_human_offset_y << ","
        << "\"calibrated_human_progress\":" << shared_state.calibrated_human_progress << ","
        << "\"mode\":" << shared_state.toggles.mode << ","
        << "\"mode_active\":" << (shared_state.toggles.mode != 0 ? "true" : "false") << ","
        << "\"mode_label\":\"" << (shared_state.toggles.mode == 0 ? "OFF" : "ACTIVE") << "\","
        << "\"aimmode\":" << static_cast<int>(cfg.aim_mode) << ","
        << "\"aimmode_label\":\"" << aimModeLabel(cfg.aim_mode) << "\","
        << "\"aim_mode\":\"" << aimModeName(cfg.aim_mode) << "\","
        << "\"aim_mode_label\":\"" << aimModeLabel(cfg.aim_mode) << "\","
        << "\"side_button_key_sequence_enabled\":"
        << (shared_state.side_button_key_sequence_enabled ? "true" : "false") << ","
        << "\"left_hold_engage\":" << (shared_state.toggles.left_hold_engage ? "true" : "false") << ","
        << "\"recoil_tune_fallback\":" << (shared_state.toggles.recoil_tune_fallback ? "true" : "false") << ","
        << "\"triggerbot_enable\":" << (cfg.triggerbot_enable ? "true" : "false") << ","
        << "\"mouse_move_suppress_on_fire_enable\":" << (cfg.mouse_move_suppress_on_fire_enable ? "true" : "false") << ","
        << "\"capture_freeze_to_center_enable\":" << (cfg.capture_freeze_to_center_enable ? "true" : "false") << ","
        << "\"third_person_offset_active\":" << (third_person_offset.active ? "true" : "false") << ","
        << "\"third_person_effective_offset_x_px\":" << third_person_offset.x_px << ","
        << "\"third_person_effective_offset_y_px\":" << third_person_offset.y_px << ","
        << "\"adaptive_capture_crop_enable\":" << (cfg.adaptive_capture_crop_enable ? "true" : "false") << ","
        << "\"adaptive_capture_crop_active\":" << (adaptive_capture_crop_active ? "true" : "false") << ","
        << "\"adaptive_capture_crop_size\":" << shared_state.adaptive_capture_crop_size << ","
        << "\"debug_preview_enable\":" << (cfg.debug_preview_enable ? "true" : "false") << ","
        << "\"debug_overlay_enable\":" << (cfg.debug_overlay_enable ? "true" : "false") << ","
        << "\"tracking_strategy\":\"" << jsonEscape(shared_state.tracking_strategy) << "\","
        << "\"target_found\":" << (shared_state.target_found ? "true" : "false") << ","
        << "\"target_speed\":" << shared_state.target_speed << ","
        << "\"pid_settled\":" << (shared_state.pid_settled ? "true" : "false") << ","
        << "\"pid_settle_error_metric_px\":" << shared_state.pid_settle_error_metric_px << ","
        << "\"pid_settle_threshold_px\":" << shared_state.pid_settle_threshold_px << ","
        << "\"lead_active\":" << (shared_state.lead_active ? "true" : "false") << ","
        << "\"lead_time_ms\":" << shared_state.lead_time_ms << ","
        << "\"kalman_prediction_enable\":" << (cfg.kalman_prediction_enable ? "true" : "false") << ","
        << "\"kalman_active\":" << (shared_state.kalman_prediction_enable ? "true" : "false") << ","
        << "\"kalman_residual_px\":" << shared_state.kalman_residual_px << ","
        << "\"kalman_max_residual_px\":" << shared_state.kalman_max_residual_px << ","
        << "\"kalman_prediction_age_ms\":" << shared_state.kalman_prediction_age_ms << ","
        << "\"kalman_predicted_only_frames\":" << shared_state.kalman_predicted_only_frames << ","
        << "\"kalman_snap_count\":" << shared_state.kalman_snap_count << ","
        << "\"predictive_pid_latency_ms\":" << shared_state.predictive_pid_latency_ms << ","
        << "\"predictive_pid_horizon_ms\":" << shared_state.predictive_pid_horizon_ms << ","
        << "\"predictive_pid_deadzone_active\":" << (shared_state.predictive_pid_deadzone_active ? "true" : "false") << ","
        << "\"target_association_enable\":" << (cfg.target_association_enable ? "true" : "false") << ","
        << "\"target_association_active_id\":" << shared_state.target_association_active_id << ","
        << "\"target_association_track_count\":" << shared_state.target_association_track_count << ","
        << "\"target_association_locked\":" << (shared_state.target_association_locked ? "true" : "false") << ","
        << "\"target_association_missing\":" << (shared_state.target_association_missing ? "true" : "false") << ","
        << "\"target_association_switch_count\":" << shared_state.target_association_switch_count << ","
        << "\"detection_dampening_ready\":" << (shared_state.detection_dampening_ready ? "true" : "false") << ","
        << "\"detection_dampening_streak\":" << shared_state.detection_dampening_streak << ","
        << "\"detection_dampening_required_frames\":" << shared_state.detection_dampening_required_frames << ","
        << "\"mouse_move_suppress_active\":" << (shared_state.mouse_move_suppress_active ? "true" : "false") << ","
        << "\"mouse_move_suppress_supported\":" << (shared_state.mouse_move_suppress_supported ? "true" : "false") << ","
        << "\"mouse_move_suppress_count\":" << shared_state.mouse_move_suppress_count << ","
        << "\"mouse_output_method\":\"" << jsonEscape(shared_state.mouse_output_method) << "\","
        << "\"mouse_output_status\":\"" << jsonEscape(shared_state.mouse_output_status) << "\","
        << "\"serial_mouse_connected\":" << (shared_state.serial_mouse_connected ? "true" : "false") << ","
        << "\"serial_mouse_error\":\"" << jsonEscape(shared_state.serial_mouse_error) << "\","
        << "\"target_cls\":" << shared_state.target_cls << ","
        << "\"aim_dx\":" << shared_state.aim_dx << ","
        << "\"aim_dy\":" << shared_state.aim_dy << ","
        << "\"legacy_recoil_output_enable\":" << (cfg.legacy_recoil_output_enable ? "true" : "false") << ","
        << "\"recoil_virtual_aim_offset_enable\":" << (cfg.recoil_virtual_aim_offset_enable ? "true" : "false") << ","
        << "\"recoil_fallback_with_target_enable\":" << (cfg.recoil_fallback_with_target_enable ? "true" : "false") << ","
        << "\"recoil_virtual_active\":" << (shared_state.recoil_virtual_active ? "true" : "false") << ","
        << "\"recoil_virtual_dx\":" << shared_state.recoil_virtual_dx << ","
        << "\"recoil_virtual_dy\":" << shared_state.recoil_virtual_dy << ","
        << "\"recoil_virtual_apply_count\":" << shared_state.recoil_virtual_apply_count << ","
        << "\"recoil_mode\":\"" << recoilModeName(shared_state.recoil.mode) << "\","
        << "\"recoil_enabled\":" << (shared_state.recoil.enabled ? "true" : "false") << ","
        << "\"recoil_ignore_mode_check\":" << (shared_state.recoil.ignore_mode_check ? "true" : "false") << ","
        << "\"recoil_mode_active\":" << (shared_state.recoil.mode_active ? "true" : "false") << ","
        << "\"recoil_hold_engage_toggle\":" << (shared_state.recoil.hold_engage_toggle ? "true" : "false") << ","
        << "\"recoil_left_pressed\":" << (shared_state.recoil.left_pressed ? "true" : "false") << ","
        << "\"recoil_x1_pressed\":" << (shared_state.recoil.x1_pressed ? "true" : "false") << ","
        << "\"recoil_trigger_pressed\":" << (shared_state.recoil.trigger_pressed ? "true" : "false") << ","
        << "\"recoil_spray_active\":" << (shared_state.recoil.spray_active ? "true" : "false") << ","
        << "\"selected_profile_id\":\"" << jsonEscape(shared_state.recoil.selected_profile_id) << "\","
        << "\"selected_profile_name\":\"" << jsonEscape(shared_state.recoil.selected_profile_name) << "\","
        << "\"recoil_profile_loaded\":" << (shared_state.recoil.profile_loaded ? "true" : "false") << ","
        << "\"recoil_shot_index\":" << shared_state.recoil.shot_index << ","
        << "\"recoil_shot_count\":" << shared_state.recoil.shot_count << ","
        << "\"recoil_scale_factor\":" << shared_state.recoil.scale_factor << ","
        << "\"recoil_horizontal_scale_factor\":" << shared_state.recoil.horizontal_scale_factor << ","
        << "\"recoil_fire_interval_ms\":" << shared_state.recoil.fire_interval_ms << ","
        << "\"recoil_scheduled_dx\":" << shared_state.recoil.scheduled_dx << ","
        << "\"recoil_scheduled_dy\":" << shared_state.recoil.scheduled_dy << ","
        << "\"recoil_last_applied_dx\":" << shared_state.recoil.last_applied_dx << ","
        << "\"recoil_last_applied_dy\":" << shared_state.recoil.last_applied_dy << ","
        << "\"recoil_last_applied_shot_index\":" << shared_state.recoil.last_applied_shot_index << ","
        << "\"recoil_apply_count\":" << shared_state.recoil.apply_count << ","
        << "\"recoil_debug_state\":\"" << jsonEscape(shared_state.recoil.debug_state) << "\","
        << "\"recoil_error\":\"" << jsonEscape(shared_state.recoil.error) << "\""
        << "}";
    return oss.str();
}

std::string buildPageHtml() {
    return R"HTML(<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Delta Native Runtime</title>
  <style>
    :root { color-scheme: dark; --bg:#0f1518; --panel:#162126; --line:#2b3b42; --text:#eef6fa; --muted:#90a5af; --accent:#f0b35a; font-family:"Segoe UI",sans-serif; }
    body { margin:0; background:linear-gradient(135deg,#0b1114,#121c21 55%,#0d1418); color:var(--text); padding:20px; }
    .panel { max-width:960px; margin:0 auto; background:rgba(22,33,38,.94); border:1px solid var(--line); border-radius:20px; overflow:hidden; }
    .hero { padding:20px 22px 14px; border-bottom:1px solid var(--line); }
    .hero h1 { margin:0 0 6px; font-size:1.8rem; }
    .hero p { margin:0; color:var(--muted); }
    .status, form { padding:18px 22px 22px; }
    .bar { padding:12px 14px; border:1px solid var(--line); border-radius:14px; background:#11191d; color:var(--muted); margin-bottom:12px; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; }
    .field { border:1px solid var(--line); border-radius:14px; padding:12px; background:#10181c; display:grid; gap:8px; }
    .field label { color:var(--muted); font-size:.92rem; }
    .field input, .field select { width:100%; padding:10px 11px; border-radius:10px; border:1px solid #34464f; background:#0c1215; color:var(--text); }
    .toggle { display:flex; align-items:center; justify-content:space-between; }
    .actions { display:flex; flex-wrap:wrap; gap:10px; margin-top:16px; }
    button { border:0; border-radius:999px; padding:12px 16px; cursor:pointer; }
    .primary { background:linear-gradient(135deg,#f0b35a,#ff8a5b); color:#15100d; font-weight:700; }
    .secondary { background:#223038; color:var(--text); border:1px solid #34464f; }
  </style>
</head>
<body>
  <main class="panel">
    <section class="hero">
      <h1>Delta Native Runtime</h1>
      <p>Live tuning for the native tracking runtime, including raw/raw-delta and legacy PID control.</p>
    </section>
    <section class="status">
      <div id="runtime" class="bar">Connecting…</div>
      <div id="message" class="bar">Loading configuration…</div>
    </section>
    <form id="form">
      <div class="grid" id="grid"></div>
      <div class="actions">
        <button class="primary" type="submit">Apply Changes</button>
        <button class="secondary" type="button" id="reload">Reload</button>
        <button class="secondary" type="button" id="reset">Reset PID</button>
      </div>
    </form>
  </main>
  <script>
    const fields = [
      {key:"pid_enable",label:"PID Enabled",type:"bool"},
      {key:"tracking_enabled",label:"Tracking Enabled",type:"bool"},
      {key:"debug_preview_enable",label:"Debug Preview",type:"bool"},
      {key:"debug_overlay_enable",label:"Debug Overlay",type:"bool"},
      {key:"capture_cached_timeout_ms",label:"Cached Capture Timeout (ms)",type:"number",step:0.1,min:0},
      {key:"async_gpu_capture_fresh_only_enable",label:"Async GPU Fresh Only",type:"bool"},
      {key:"tensorrt_inline_fresh_only_enable",label:"TensorRT Fresh Only",type:"bool"},
      {key:"display_rate_servo_enable",label:"Display Rate Servo",type:"bool"},
      {key:"display_rate_servo_hz",label:"Display Servo Hz",type:"number",step:1,min:0},
      {key:"display_rate_servo_max_target_age_ms",label:"Servo Max Target Age (ms)",type:"number",step:1,min:0},
      {key:"body_y_ratio",label:"Body Aim Y Ratio",type:"number",step:0.01,min:0},
      {key:"head_x_ratio",label:"Head Aim X Ratio",type:"number",step:0.01},
      {key:"head_y_ratio",label:"Head Aim Y Ratio",type:"number",step:0.01,min:0},
      {key:"tracking_strategy",label:"Tracking Strategy",type:"select",options:[{value:"raw",label:"Raw Detection"},{value:"raw_delta",label:"Raw + Velocity"},{value:"legacy_pid",label:"Legacy PID"},{value:"predictive_pid",label:"Predictive PID"}]},
      {key:"kalman_prediction_enable",label:"Kalman Prediction",type:"bool"},
      {key:"kalman_process_noise",label:"Kalman Process Noise",type:"number",step:0.001,min:0},
      {key:"kalman_measurement_noise",label:"Kalman Measurement Noise",type:"number",step:0.001,min:0},
      {key:"tracking_velocity_alpha",label:"Velocity Beta",type:"number",step:0.001},
      {key:"kp",label:"Kp (X/Y)",type:"number",step:0.001},
      {key:"ki",label:"Ki (X/Y)",type:"number",step:0.001},
      {key:"kd",label:"Kd (X/Y)",type:"number",step:0.001},
      {key:"integral_limit",label:"Integral Limit",type:"number",step:1},
      {key:"anti_windup_gain",label:"Anti-Windup Gain",type:"number",step:0.001},
      {key:"derivative_alpha",label:"Derivative Alpha",type:"number",step:0.001},
      {key:"output_limit",label:"PID Output Limit",type:"number",step:1},
      {key:"pid_settle_enable",label:"PID Settle Gate",type:"bool"},
      {key:"pid_settle_error_px",label:"PID Settle Error (px)",type:"number",step:0.1,min:0},
      {key:"pid_settle_threshold_min_scale",label:"PID Settle Min Scale",type:"number",step:0.001,min:0},
      {key:"pid_settle_threshold_max_scale",label:"PID Settle Max Scale",type:"number",step:0.001,min:0},
      {key:"pid_settle_stable_frames",label:"PID Settle Stable Frames",type:"number",step:1,min:1},
      {key:"pid_settle_error_delta_px",label:"PID Settle Error Delta (px)",type:"number",step:0.1,min:0},
      {key:"pid_settle_pre_output_scale",label:"PID Pre-Settle Scale",type:"number",step:0.001,min:0,max:1},
      {key:"legacy_pid_lock_error_px",label:"Legacy PID Lock Error (px)",type:"number",step:0.1,min:0},
      {key:"legacy_pid_speed_multiplier",label:"Legacy PID Speed Multiplier",type:"number",step:0.001},
      {key:"legacy_pid_threshold_min_scale",label:"Legacy PID Min Scale",type:"number",step:0.001,min:0},
      {key:"legacy_pid_threshold_max_scale",label:"Legacy PID Max Scale",type:"number",step:0.001,min:0},
      {key:"legacy_pid_transition_sharpness",label:"Legacy PID Transition Sharpness",type:"number",step:0.001,min:0},
      {key:"legacy_pid_transition_midpoint",label:"Legacy PID Transition Midpoint",type:"number",step:0.001},
      {key:"legacy_pid_stable_frames",label:"Legacy PID Stable Frames",type:"number",step:1,min:1},
      {key:"legacy_pid_error_delta_px",label:"Legacy PID Error Delta (px)",type:"number",step:0.1,min:0},
      {key:"legacy_pid_prelock_scale",label:"Legacy PID Prelock Scale",type:"number",step:0.001,min:0,max:1},
      {key:"sticky_bias_px",label:"Sticky Bias (px)",type:"number",step:1},
      {key:"target_guard_enable",label:"Target Guard",type:"bool"},
      {key:"target_guard_commit_frames",label:"Target Guard Commit Frames",type:"number",step:1,min:1},
      {key:"target_guard_hold_frames",label:"Target Guard Hold Frames",type:"number",step:1,min:0},
      {key:"target_guard_window_scale",label:"Target Guard Window Scale",type:"number",step:0.01,min:0.1},
      {key:"target_guard_min_window_px",label:"Target Guard Min Window (px)",type:"number",step:1,min:1},
      {key:"prediction_time",label:"Lead Time (s)",type:"number",step:0.001},
      {key:"target_max_lost_frames",label:"Max Lost Frames",type:"number",step:1,min:1},
      {key:"model_conf",label:"Model Conf",type:"number",step:0.001,min:0,max:1},
      {key:"detection_min_conf",label:"Detection Min Conf",type:"number",step:0.001,min:0,max:1},
      {key:"detection_box_scale",label:"Detection Box Scale",type:"number",step:0.01,min:0.05,max:2},
      {key:"adaptive_capture_crop_enable",label:"Adaptive Crop",type:"bool"},
      {key:"adaptive_capture_crop_min_size",label:"Adaptive Crop Min",type:"number",step:1,min:1},
      {key:"adaptive_capture_crop_search_size",label:"Adaptive Crop Search",type:"number",step:1,min:1},
      {key:"adaptive_capture_crop_max_size",label:"Adaptive Crop Max",type:"number",step:1,min:1},
      {key:"adaptive_capture_crop_target_box_input_px",label:"Target Box Input Px",type:"number",step:1,min:1},
      {key:"adaptive_capture_crop_smoothing_alpha",label:"Adaptive Crop Smoothing",type:"number",step:0.001,min:0,max:1},
      {key:"adaptive_capture_crop_edge_margin_ratio",label:"Crop Edge Margin Ratio",type:"number",step:0.001,min:0,max:0.49},
      {key:"adaptive_capture_crop_step_px",label:"Adaptive Crop Step",type:"number",step:1,min:1},
      {key:"ego_motion_comp_enable",label:"Ego Motion Comp",type:"bool"},
      {key:"ego_motion_comp_gain_x",label:"Ego Comp Gain X",type:"number",step:0.001},
      {key:"ego_motion_comp_gain_y",label:"Ego Comp Gain Y",type:"number",step:0.001},
      {key:"ego_motion_error_gate_enable",label:"Ego Error Gate",type:"bool"},
      {key:"ego_motion_error_gate_px",label:"Ego Gate Error (px)",type:"number",step:1,min:0},
      {key:"ego_motion_error_gate_normalize_by_box",label:"Ego Gate Normalize By Box",type:"bool"},
      {key:"ego_motion_error_gate_norm_threshold",label:"Ego Gate Norm Threshold",type:"number",step:0.01,min:0},
      {key:"ego_motion_reset_on_switch",label:"Reset Ego On Switch",type:"bool"},
      {key:"triggerbot_enable",label:"Trigger Bot",type:"bool"},
      {key:"triggerbot_click_hold_s",label:"Trigger Hold (s)",type:"number",step:0.001,min:0},
      {key:"triggerbot_click_cooldown_s",label:"Trigger Cooldown (s)",type:"number",step:0.001,min:0},
      {key:"side_button_key_sequence_use_right_click",label:"F5 X1 Step 1: Use Right Click",type:"bool"},
      {key:"side_button_key_sequence_right_click_hold_ms",label:"F5 X1 Step 1: Right Click Hold (ms)",type:"number",step:0.001,min:0},
      {key:"side_button_key_sequence_use_left_click",label:"F5 X1 Step 2: Use Left Click",type:"bool"},
      {key:"side_button_key_sequence_left_click_hold_ms",label:"F5 X1 Step 2: Left Click Hold (ms)",type:"number",step:0.001,min:0},
      {key:"side_button_key_sequence_use_key3",label:"F5 X1 Step 3: Use Key 3",type:"bool"},
      {key:"side_button_key_sequence_key3_press_time_ms",label:"F5 X1 Step 3: Key 3 Hold (ms)",type:"number",step:0.001,min:0},
      {key:"side_button_key_sequence_use_key1",label:"F5 X1 Step 4: Use Key 1",type:"bool"},
      {key:"side_button_key_sequence_key1_press_time_ms",label:"F5 X1 Step 4: Key 1 Hold (ms)",type:"number",step:0.001,min:0},
      {key:"side_button_key_sequence_loop_delay_ms",label:"F5 X1 Step 5: Wait Before Next Loop (ms)",type:"number",step:0.001,min:0},
      {key:"legacy_recoil_output_enable",label:"Direct Legacy Recoil Output",type:"bool"},
      {key:"recoil_compensation_y_rate_px_s",label:"Recoil Comp Y Rate (px/s)",type:"number",step:1},
      {key:"recoil_compensation_y_px",label:"Legacy Recoil Comp Y (px/cmd)",type:"number",step:0.1},
      {key:"recoil_virtual_aim_offset_enable",label:"Virtual Recoil Aim Offset",type:"bool"},
      {key:"recoil_fallback_with_target_enable",label:"Recoil Fallback With Target",type:"bool"},
      {key:"left_hold_engage_button",label:"F6 Engage Button",type:"select",options:[{value:"rightkey",label:"Right Key"},{value:"leftkey",label:"Left Key"},{value:"x1",label:"X1 Side Button"},{value:"both",label:"Left / Right / X1"}]},
      {key:"recoil_tune_fallback_ignore_mode_check",label:"F7 Ignore Mode Check",type:"bool"},
      {key:"sendinput_gain_x",label:"SendInput Gain X",type:"number",step:0.001},
      {key:"sendinput_gain_y",label:"SendInput Gain Y",type:"number",step:0.001},
      {key:"sendinput_max_step",label:"SendInput Max Step",type:"number",step:1,min:1},
      {key:"raw_max_step_y",label:"Raw Max Step Y",type:"number",step:1,min:1}
    ];
    const grid = document.getElementById("grid");
    const runtime = document.getElementById("runtime");
    const message = document.getElementById("message");
    const form = document.getElementById("form");
    function setMessage(text){ message.textContent = text; }
    function buildFields(){
      for(const field of fields){
        const wrap=document.createElement("div");
        wrap.className=field.type==="bool"?"field toggle":"field";
        const label=document.createElement("label");
        label.htmlFor=field.key; label.textContent=field.label; wrap.appendChild(label);
        let input;
        if(field.type==="select"){ input=document.createElement("select"); for(const opt of field.options){ const o=document.createElement("option"); o.value=opt.value; o.textContent=opt.label; input.appendChild(o);} }
        else {
          input=document.createElement("input");
          input.type=field.type==="bool"?"checkbox":"number";
          if(field.type==="number"){
            input.step="any";
            if(field.min !== undefined) input.min=String(field.min);
            if(field.max !== undefined) input.max=String(field.max);
          }
        }
        input.id=field.key; wrap.appendChild(input); grid.appendChild(wrap);
      }
    }
    function applyConfig(cfg){
      for(const field of fields){
        const input=document.getElementById(field.key); if(!input) continue;
        if(field.type==="bool") input.checked=Boolean(cfg[field.key]);
        else input.value=cfg[field.key];
      }
    }
    function renderStatus(status){
      const settle=status.target_found ? `${status.pid_settled ? "settled" : "gating"} ${Number(status.pid_settle_error_metric_px||0).toFixed(1)}/${Number(status.pid_settle_threshold_px||0).toFixed(1)}` : "n/a";
      const kalman=status.kalman_prediction_enable ? `kalman ${status.kalman_active ? "ON" : "idle"} r ${Number(status.kalman_residual_px||0).toFixed(1)}/${Number(status.kalman_max_residual_px||0).toFixed(1)} age ${Number(status.kalman_prediction_age_ms||0).toFixed(1)}ms drop ${Number(status.kalman_predicted_only_frames||0)} snap ${Number(status.kalman_snap_count||0)}` : "kalman off";
      const crop=status.adaptive_capture_crop_enable ? `adaptive crop ${Number(status.adaptive_capture_crop_size||0)}px` : "fixed crop";
      runtime.textContent=`Runtime ${status.running ? "running" : "stopped"} | mode ${status.mode_label} | aim ${status.aimmode_label} | preview ${status.debug_preview_enable ? "ON" : "OFF"} | overlay ${status.debug_overlay_enable ? "ON" : "OFF"} | F5 X1 custom sequence ${status.side_button_key_sequence_enabled ? "ON" : "OFF"} | ${crop} | track ${status.tracking_strategy} | ${kalman} | target ${status.target_found ? "locked" : "none"} | speed ${Number(status.target_speed).toFixed(1)} | settle ${settle} | cmd (${status.aim_dx}, ${status.aim_dy})`;
    }
    function collectPayload(){
      const payload={};
      for(const field of fields){
        const input=document.getElementById(field.key); if(!input) continue;
        if(field.type==="bool") payload[field.key]=Boolean(input.checked);
        else if(field.type==="select") payload[field.key]=String(input.value);
        else payload[field.key]=Number(input.value);
      }
      return payload;
    }
    async function requestJson(path, options={}){
      const res=await fetch(path, options); const data=await res.json();
      if(!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return data;
    }
    async function loadAll(){
      const payload=await requestJson("/api/pid");
      applyConfig(payload.config); renderStatus(payload.status); setMessage("Loaded runtime values.");
    }
    async function refreshStatus(){
      try { const payload=await requestJson("/api/pid/status"); renderStatus(payload.status); } catch(err) { runtime.textContent=err.message; }
    }
    form.addEventListener("submit", async (event)=>{ event.preventDefault(); try { const payload=await requestJson("/api/pid",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(collectPayload())}); applyConfig(payload.config); renderStatus(payload.status); setMessage("Applied runtime changes."); } catch(err) { setMessage(err.message); } });
    document.getElementById("reload").addEventListener("click", ()=>loadAll().catch(err=>setMessage(err.message)));
    document.getElementById("reset").addEventListener("click", async ()=>{ try { const payload=await requestJson("/api/pid/reset",{method:"POST"}); renderStatus(payload.status); setMessage("PID reset requested."); } catch(err) { setMessage(err.message); } });
    buildFields();
    loadAll().catch(err=>setMessage(err.message));
    window.setInterval(refreshStatus, 1000);
  </script>
</body>
</html>)HTML";
}

std::string buildRuntimePageHtml() {
    return std::string(R"HTML(<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Delta Runtime</title><style>
body{margin:0;padding:18px;background:#0f1518;color:#eef6fa;font:14px "Segoe UI",sans-serif}main{max-width:1240px;margin:0 auto}section{background:#162126;border:1px solid #2b3b42;border-radius:16px;padding:16px;margin:0 0 16px}h1,h2,h3{margin:0 0 10px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}.field{display:grid;gap:6px}.toggle{display:flex;align-items:center;justify-content:space-between;gap:8px}.bar{padding:10px 12px;border:1px solid #2b3b42;border-radius:12px;background:#10181c;margin:0 0 10px;color:#c7d7de}.chip{padding:9px 10px;border:1px solid #34464f;border-radius:10px;background:#0c1215;color:#eef6fa}.tuning-groups{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}.config-group{border:1px solid #2b3b42;border-radius:14px;background:#10181c;padding:14px}.config-group h3{font-size:14px;letter-spacing:.02em;color:#f0b35a;margin-bottom:12px}.group-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}input,select,a,button{box-sizing:border-box}input,select,a{width:100%;padding:9px 10px;border-radius:10px;border:1px solid #34464f;background:#0c1215;color:#eef6fa;text-decoration:none}button{padding:10px 14px;border:0;border-radius:999px;cursor:pointer}button.primary{background:#f0b35a;color:#1e1408;font-weight:700}button.secondary{background:#223038;color:#eef6fa;border:1px solid #34464f}.actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:14px}
</style></head><body><main>
<section><h1>Delta Native Runtime</h1><div id="runtime" class="bar">Connecting...</div><div id="message" class="bar">Loading configuration...</div><div id="strategy-note" class="bar">Loading strategy note...</div></section>
<section><h2>Mode Toggles</h2><div class="grid"><div class="field"><label for="aim-mode">F4 Aim Mode</label><select id="aim-mode"><option value="head">Head</option><option value="body">Body</option><option value="hybrid">Hybrid</option></select></div><div class="field"><label>XBUTTON2 Mode</label><div id="toggle-mode" class="chip">Loading...</div></div><div class="field"><label>F5 X1 Sequence</label><div id="toggle-f5" class="chip">Loading...</div></div><div class="field"><label>F6 Left-Hold Engage</label><div id="toggle-f6" class="chip">Loading...</div></div><div class="field"><label>F7 Recoil Fallback</label><div id="toggle-f7" class="chip">Loading...</div></div><div class="field"><label>F8 TriggerBot</label><div id="toggle-f8" class="chip">Loading...</div></div></div></section>
<section><h2>Advanced Recoil</h2><div class="grid"><div class="field"><label for="recoil-mode">Recoil Mode</label><select id="recoil-mode"><option value="legacy">Legacy</option><option value="advanced_profile">Advanced Profile</option></select></div><div class="field"><label for="recoil-profile">Saved Profiles</label><select id="recoil-profile"></select></div><div class="field"><label for="recoil-editor-link">Profile Editor</label><a id="recoil-editor-link" href="http://127.0.0.1:8766/" target="_blank" rel="noreferrer">Open Python Recoil Editor</a></div></div><div id="recoil-status" class="bar">Loading recoil status...</div><div id="recoil-debug" class="bar">Loading recoil debug...</div><div class="actions"><button class="primary" type="button" id="recoil-apply">Apply Recoil Selection</button><button class="secondary" type="button" id="recoil-refresh">Refresh Recoil Profiles</button></div></section>
<section><h2>Runtime Tuning</h2><div id="input-status" class="bar">Mouse output: loading...</div><form id="form"><div class="tuning-groups" id="groups"></div><div class="actions"><button class="primary" type="submit">Apply Runtime Changes</button><button class="secondary" type="button" id="input-reconnect">Retry Serial Connection</button><button class="secondary" type="button" id="reload">Reload</button><button class="secondary" type="button" id="reset">Reset PID</button></div></form></section>
<script>
const F=[
{g:"General",k:"pid_enable",l:"PID Enabled",t:"b"},{g:"General",k:"tracking_enabled",l:"Tracking Enabled",t:"b"},{g:"General",k:"debug_preview_enable",l:"Debug Preview",t:"b"},{g:"General",k:"debug_overlay_enable",l:"Debug Overlay",t:"b"},{g:"General",k:"capture_cached_timeout_ms",l:"Cached Capture Timeout (ms)",t:"n",s:0.1,n:0},{g:"General",k:"async_gpu_capture_fresh_only_enable",l:"Async GPU Fresh Only",t:"b"},{g:"General",k:"tensorrt_inline_fresh_only_enable",l:"TensorRT Fresh Only",t:"b"},{g:"General",k:"display_rate_servo_enable",l:"Display Rate Servo",t:"b"},{g:"General",k:"display_rate_servo_hz",l:"Display Servo Hz",t:"n",s:1,n:0},{g:"General",k:"display_rate_servo_max_target_age_ms",l:"Servo Max Target Age (ms)",t:"n",s:1,n:0},{g:"General",k:"model_conf",l:"Model Conf",t:"n",s:0.001,n:0,x:1},{g:"General",k:"detection_min_conf",l:"Detection Min Conf",t:"n",s:0.001,n:0,x:1},{g:"General",k:"detection_box_scale",l:"Detection Box Scale",t:"n",s:0.01,n:0.05,x:2},
{g:"Adaptive Crop",k:"adaptive_capture_crop_enable",l:"Adaptive Crop",t:"b"},{g:"Adaptive Crop",k:"adaptive_capture_crop_min_size",l:"Min Size",t:"n",s:1,n:1},{g:"Adaptive Crop",k:"adaptive_capture_crop_search_size",l:"Search Size",t:"n",s:1,n:1},{g:"Adaptive Crop",k:"adaptive_capture_crop_max_size",l:"Max Size",t:"n",s:1,n:1},{g:"Adaptive Crop",k:"adaptive_capture_crop_target_box_input_px",l:"Target Box Input Px",t:"n",s:1,n:1},{g:"Adaptive Crop",k:"adaptive_capture_crop_smoothing_alpha",l:"Smoothing Alpha",t:"n",s:0.001,n:0,x:1},{g:"Adaptive Crop",k:"adaptive_capture_crop_edge_margin_ratio",l:"Edge Margin Ratio",t:"n",s:0.001,n:0,x:0.49},{g:"Adaptive Crop",k:"adaptive_capture_crop_step_px",l:"Step Px",t:"n",s:1,n:1},
{g:"Aim & Selection",k:"body_y_ratio",l:"Body Aim Y Ratio",t:"n",s:0.01,n:0},{g:"Aim & Selection",k:"head_x_ratio",l:"Head Aim X Ratio",t:"n",s:0.01},{g:"Aim & Selection",k:"head_y_ratio",l:"Head Aim Y Ratio",t:"n",s:0.01,n:0},{g:"Aim & Selection",k:"tracking_strategy",l:"Tracking Strategy",t:"s",o:[["raw","Raw Detection"],["raw_delta","Raw + Velocity"],["legacy_pid","Legacy PID"],["predictive_pid","Predictive PID"]]},{g:"Aim & Selection",k:"detection_dampening_enable",l:"Detection Dampening",t:"b"},{g:"Aim & Selection",k:"detection_dampening_stable_frames",l:"Dampening Frames",t:"n",s:1,n:1},{g:"Aim & Selection",k:"kalman_prediction_enable",l:"Kalman Prediction",t:"b"},{g:"Aim & Selection",k:"kalman_process_noise",l:"Kalman Process Noise",t:"n",s:0.001,n:0},{g:"Aim & Selection",k:"kalman_measurement_noise",l:"Kalman Measurement Noise",t:"n",s:0.001,n:0},{g:"Aim & Selection",k:"sticky_bias_px",l:"Sticky Bias (px)",t:"n",s:1},{g:"Aim & Selection",k:"target_max_lost_frames",l:"Max Lost Frames",t:"n",s:1,n:1},
{g:"Motion Continuity (Experimental)",k:"motion_stability_enable",l:"Motion Stability",t:"b"},
{g:"Motion Continuity (Experimental)",k:"motion_identity_enable",l:"Motion Identity Matching",t:"b"},
{g:"Motion Continuity (Experimental)",k:"motion_max_speed_px_s",l:"Maximum Target Speed (px/s)",t:"n",s:1,n:0.01},
{g:"Motion Continuity (Experimental)",k:"motion_residual_scale",l:"Match Residual Scale (box widths)",t:"n",s:0.01,n:0.01},
{g:"Motion Continuity (Experimental)",k:"motion_confirmation_window_ms",l:"Confirmation Window (ms)",t:"n",s:1,n:0.01},
{g:"Motion Continuity (Experimental)",k:"motion_prediction_timeout_ms",l:"Prediction Timeout (ms)",t:"n",s:1,n:0.01},
{g:"Motion Continuity (Experimental)",k:"motion_match_margin",l:"Matching Advantage Margin",t:"n",s:0.01,n:0},
{g:"Motion Continuity (Experimental)",k:"motion_prediction_max_displacement_px",l:"Maximum Prediction Displacement (px)",t:"n",s:1,n:0.01},
{g:"Command Freshness",k:"command_max_observation_age_ms",l:"Maximum Observation Age at Dispatch (ms)",t:"n",s:1,n:0.01},
{g:"Target Association",k:"target_association_enable",l:"Target Association",t:"b"},{g:"Target Association",k:"target_association_min_iou",l:"Min IoU",t:"n",s:0.001,n:0,x:1},{g:"Target Association",k:"target_association_max_distance_px",l:"Max Distance (px)",t:"n",s:1,n:1},{g:"Target Association",k:"target_association_speed_distance_gain",l:"Speed Distance Gain",t:"n",s:0.001,n:0},{g:"Target Association",k:"target_association_iou_weight",l:"IoU Weight",t:"n",s:0.001,n:0},{g:"Target Association",k:"target_association_distance_weight",l:"Distance Weight",t:"n",s:0.001,n:0},{g:"Target Association",k:"target_association_confidence_weight",l:"Confidence Weight",t:"n",s:0.001,n:0},{g:"Target Association",k:"target_association_same_class_bonus",l:"Same Class Bonus",t:"n",s:0.001,n:0},{g:"Target Association",k:"target_association_locked_bonus",l:"Locked ID Bonus",t:"n",s:0.001,n:0},{g:"Target Association",k:"target_association_min_match_score",l:"Min Match Score",t:"n",s:0.001,n:0},{g:"Target Association",k:"target_association_lock_hold_frames",l:"Lock Hold Frames",t:"n",s:1,n:0},{g:"Target Association",k:"target_association_hybrid_class_switch_enable",l:"Hybrid Class Switch",t:"b"},{g:"Target Association",k:"target_association_hybrid_class_switch_distance_px",l:"Hybrid Switch Distance (px)",t:"n",s:1,n:1},
{g:"Tracking & PID",k:"tracking_velocity_alpha",l:"Velocity Beta",t:"n",s:0.001},{g:"Tracking & PID",k:"kp",l:"Kp (X/Y)",t:"n",s:0.001},{g:"Tracking & PID",k:"ki",l:"Ki (X/Y)",t:"n",s:0.001},{g:"Tracking & PID",k:"kd",l:"Kd (X/Y)",t:"n",s:0.001},{g:"Tracking & PID",k:"integral_limit",l:"Integral Limit",t:"n",s:1},{g:"Tracking & PID",k:"anti_windup_gain",l:"Anti-Windup Gain",t:"n",s:0.001},{g:"Tracking & PID",k:"derivative_alpha",l:"Derivative Alpha",t:"n",s:0.001},{g:"Tracking & PID",k:"output_limit",l:"PID Output Limit",t:"n",s:1},{g:"Tracking & PID",k:"raw_max_step_x",l:"Raw Max Step X",t:"n",s:1,n:1},{g:"Tracking & PID",k:"raw_max_step_y",l:"Raw Max Step Y",t:"n",s:1,n:1},
{g:"PID Settle",k:"pid_settle_enable",l:"PID Settle Gate",t:"b"},{g:"PID Settle",k:"pid_settle_error_px",l:"PID Settle Error (px)",t:"n",s:0.1,n:0},{g:"PID Settle",k:"pid_settle_threshold_min_scale",l:"PID Settle Min Scale",t:"n",s:0.001,n:0},{g:"PID Settle",k:"pid_settle_threshold_max_scale",l:"PID Settle Max Scale",t:"n",s:0.001,n:0},{g:"PID Settle",k:"pid_settle_stable_frames",l:"PID Settle Stable Frames",t:"n",s:1,n:1},{g:"PID Settle",k:"pid_settle_error_delta_px",l:"PID Settle Error Delta (px)",t:"n",s:0.1,n:0},{g:"PID Settle",k:"pid_settle_pre_output_scale",l:"PID Pre-Settle Scale",t:"n",s:0.001,n:0,x:1},
)HTML")
        + R"HTML(
{g:"Legacy PID",k:"legacy_pid_lock_error_px",l:"Legacy PID Lock Error (px)",t:"n",s:0.1,n:0},{g:"Legacy PID",k:"legacy_pid_speed_multiplier",l:"Legacy PID Speed Multiplier",t:"n",s:0.001},{g:"Legacy PID",k:"legacy_pid_threshold_min_scale",l:"Legacy PID Min Scale",t:"n",s:0.001,n:0},{g:"Legacy PID",k:"legacy_pid_threshold_max_scale",l:"Legacy PID Max Scale",t:"n",s:0.001,n:0},{g:"Legacy PID",k:"legacy_pid_transition_sharpness",l:"Legacy PID Transition Sharpness",t:"n",s:0.001,n:0},{g:"Legacy PID",k:"legacy_pid_transition_midpoint",l:"Legacy PID Transition Midpoint",t:"n",s:0.001},{g:"Legacy PID",k:"legacy_pid_stable_frames",l:"Legacy PID Stable Frames",t:"n",s:1,n:1},{g:"Legacy PID",k:"legacy_pid_error_delta_px",l:"Legacy PID Error Delta (px)",t:"n",s:0.1,n:0},{g:"Legacy PID",k:"legacy_pid_prelock_scale",l:"Legacy PID Prelock Scale",t:"n",s:0.001,n:0,x:1},
{g:"Calibrated Control",k:"calibrated_control_enable",l:"Experimental Calibrated Control",t:"b"},{g:"Calibrated Control",k:"calibrated_pixels_per_count_x",l:"Horizontal Pixels per Command Count",t:"n",s:0.001,n:0.001,x:100},{g:"Calibrated Control",k:"calibrated_pixels_per_count_y",l:"Vertical Pixels per Command Count",t:"n",s:0.001,n:0.001,x:100},{g:"Calibrated Control",k:"calibrated_response_time_s",l:"Center Correction Time (s)",t:"n",s:0.001,n:0.02,x:1},{g:"Calibrated Control",k:"calibrated_response_delay_ms",l:"Camera Response Delay (ms)",t:"n",s:0.1,n:0,x:50},
{g:"Predictive PID",k:"predictive_pid_kp",l:"Predictive Kp",t:"n",s:0.001},{g:"Predictive PID",k:"predictive_pid_ki",l:"Predictive Ki",t:"n",s:0.001},{g:"Predictive PID",k:"predictive_pid_kd",l:"Predictive Kd",t:"n",s:0.001},{g:"Predictive PID",k:"predictive_pid_pred_weight_x",l:"Prediction Weight X",t:"n",s:0.001},{g:"Predictive PID",k:"predictive_pid_pred_weight_y",l:"Prediction Weight Y",t:"n",s:0.001},{g:"Predictive PID",k:"predictive_pid_init_scale",l:"Initial P Scale",t:"n",s:0.001,n:0,x:1},{g:"Predictive PID",k:"predictive_pid_ramp_time_s",l:"P Ramp Time (s)",t:"n",s:0.001,n:0},{g:"Predictive PID",k:"predictive_pid_integral_limit",l:"Integral Limit",t:"n",s:1,n:0},{g:"Predictive PID",k:"predictive_pid_derivative_limit",l:"Derivative Limit",t:"n",s:1,n:0},{g:"Predictive PID",k:"predictive_pid_output_limit",l:"Output Limit",t:"n",s:1,n:0},
{g:"Predictive PID",k:"predictive_pid_velocity_alpha",l:"Velocity Alpha",t:"n",s:0.001,n:0,x:1},{g:"Predictive PID",k:"predictive_pid_acceleration_alpha",l:"Acceleration Alpha",t:"n",s:0.001,n:0,x:1},{g:"Predictive PID",k:"predictive_pid_max_velocity_px_s",l:"Max Velocity (px/s)",t:"n",s:1,n:0},{g:"Predictive PID",k:"predictive_pid_max_acceleration_px_s",l:"Max Accel (px/s2)",t:"n",s:1,n:0},{g:"Predictive PID",k:"predictive_pid_reverse_gate_px",l:"Reverse Gate (px)",t:"n",s:0.1,n:0},{g:"Predictive PID",k:"predictive_pid_reverse_scale",l:"Reverse Scale",t:"n",s:0.001,n:0,x:1},{g:"Predictive PID",k:"predictive_pid_prediction_error_scale",l:"Prediction Error Scale",t:"n",s:0.001,n:0},{g:"Predictive PID",k:"predictive_pid_prediction_min_px",l:"Prediction Min (px)",t:"n",s:0.1,n:0},{g:"Predictive PID",k:"predictive_pid_prediction_max_px",l:"Prediction Max (px)",t:"n",s:0.1,n:0},{g:"Predictive PID",k:"predictive_pid_latency_comp_enable",l:"Latency Comp",t:"b"},{g:"Predictive PID",k:"predictive_pid_latency_auto_enable",l:"Auto Latency",t:"b"},{g:"Predictive PID",k:"predictive_pid_latency_bias_s",l:"Latency Bias (s)",t:"n",s:0.001,n:0},{g:"Predictive PID",k:"predictive_pid_latency_max_s",l:"Latency Max (s)",t:"n",s:0.001,n:0},{g:"Predictive PID",k:"predictive_pid_deadzone_enable",l:"Dead Zone",t:"b"},{g:"Predictive PID",k:"predictive_pid_deadzone_enter_px",l:"Dead Zone Enter (px)",t:"n",s:0.1,n:0},{g:"Predictive PID",k:"predictive_pid_deadzone_exit_px",l:"Dead Zone Exit (px)",t:"n",s:0.1,n:0},{g:"Predictive PID",k:"predictive_pid_deadzone_enter_ratio",l:"Dead Zone Enter Ratio",t:"n",s:0.001,n:0,x:1},{g:"Predictive PID",k:"predictive_pid_deadzone_exit_ratio",l:"Dead Zone Exit Ratio",t:"n",s:0.001,n:0,x:1},
{g:"Calibrated Human Motion",k:"predictive_pid_human_motion_enable",l:"Enable Human Motion",t:"b"},{g:"Calibrated Human Motion",k:"calibrated_human_fitts_enable",l:"Fitts Acquisition Timing",t:"b"},{g:"Calibrated Human Motion",k:"calibrated_human_overshoot_enable",l:"Occasional Overshoot + Correction",t:"b"},{g:"Calibrated Human Motion",k:"calibrated_human_drift_enable",l:"Smooth OU Drift",t:"b"},{g:"Calibrated Human Motion",k:"calibrated_human_tremor_enable",l:"Acquisition Tremor",t:"b"},{g:"Calibrated Human Motion",k:"calibrated_human_noise_enable",l:"Speed-dependent Noise",t:"b"},{g:"Calibrated Human Motion",k:"calibrated_human_curve_scale",l:"Acquisition Curve Scale",t:"n",s:0.005,n:0,x:0.15},{g:"Calibrated Human Motion",k:"calibrated_human_duration_ms",l:"Acquisition Timeout (ms)",t:"n",s:10,n:120,x:400},{g:"Calibrated Human Motion",k:"calibrated_human_max_offset_px",l:"Maximum Bend (px)",t:"n",s:0.5,n:0,x:12},
{g:"Shared Human Motion Tuning",k:"predictive_pid_human_fitts_a_ms",l:"Fitts A (ms)",t:"n",s:1,n:0},{g:"Shared Human Motion Tuning",k:"predictive_pid_human_fitts_b_ms",l:"Fitts B (ms)",t:"n",s:1,n:0},{g:"Shared Human Motion Tuning",k:"predictive_pid_human_target_width_px",l:"Fallback Target Width (px)",t:"n",s:1,n:1},{g:"Shared Human Motion Tuning",k:"predictive_pid_human_overshoot_probability",l:"Overshoot Probability",t:"n",s:0.01,n:0,x:1},{g:"Shared Human Motion Tuning",k:"predictive_pid_human_curvature_scale",l:"SigmaDrift Curvature (calibrated off)",t:"n",s:0.001,n:0},{g:"Shared Human Motion Tuning",k:"predictive_pid_human_ou_sigma",l:"OU Drift Sigma",t:"n",s:0.1,n:0},{g:"Shared Human Motion Tuning",k:"predictive_pid_human_tremor_amplitude_px",l:"Tremor Max (px)",t:"n",s:0.05,n:0},{g:"Shared Human Motion Tuning",k:"predictive_pid_human_signal_noise",l:"Signal Noise",t:"n",s:0.005,n:0},{g:"Shared Human Motion Tuning",k:"predictive_pid_human_sample_interval_ms",l:"Mean Sample Interval (ms)",t:"n",s:0.1,n:0.1},
{g:"Target Guard",k:"target_guard_enable",l:"Target Guard",t:"b"},{g:"Target Guard",k:"target_guard_commit_frames",l:"Target Guard Commit Frames",t:"n",s:1,n:1},{g:"Target Guard",k:"target_guard_hold_frames",l:"Target Guard Hold Frames",t:"n",s:1,n:0},{g:"Target Guard",k:"target_guard_window_scale",l:"Target Guard Window Scale",t:"n",s:0.01,n:0.1},{g:"Target Guard",k:"target_guard_min_window_px",l:"Target Guard Min Window (px)",t:"n",s:1,n:1},
{g:"Target Lead",k:"target_lead_enable",l:"Target Lead",t:"b"},{g:"Target Lead",k:"target_lead_commit_frames",l:"Target Lead Commit Frames",t:"n",s:1,n:1},{g:"Target Lead",k:"target_lead_auto_latency_enable",l:"Target Lead Auto Latency",t:"b"},{g:"Target Lead",k:"target_lead_max_time_s",l:"Target Lead Max Time (s)",t:"n",s:0.001,n:0},{g:"Target Lead",k:"target_lead_min_speed_px_s",l:"Target Lead Min Speed (px/s)",t:"n",s:1,n:0},{g:"Target Lead",k:"target_lead_max_offset_box_scale",l:"Target Lead Max Box Scale",t:"n",s:0.01,n:0},{g:"Target Lead",k:"target_lead_smoothing_alpha",l:"Target Lead Smoothing",t:"n",s:0.001,n:0,x:1},{g:"Target Lead",k:"prediction_time",l:"Target Lead Manual Bias (s)",t:"n",s:0.001},
{g:"TriggerBot",k:"triggerbot_enable",l:"Trigger Bot",t:"b"},{g:"TriggerBot",k:"triggerbot_arm_scale_x",l:"Trigger Arm X Scale",t:"n",s:0.01,n:0},{g:"TriggerBot",k:"triggerbot_arm_scale_y",l:"Trigger Arm Y Scale",t:"n",s:0.01,n:0},{g:"TriggerBot",k:"triggerbot_arm_min_x_px",l:"Trigger Arm Min X (px)",t:"n",s:1,n:0},{g:"TriggerBot",k:"triggerbot_arm_min_y_px",l:"Trigger Arm Min Y (px)",t:"n",s:1,n:0},{g:"TriggerBot",k:"triggerbot_click_hold_s",l:"Trigger Hold (s)",t:"n",s:0.001,n:0},{g:"TriggerBot",k:"triggerbot_click_cooldown_s",l:"Trigger Cooldown (s)",t:"n",s:0.001,n:0},
{g:"Ego Motion",k:"ego_motion_comp_enable",l:"Ego Motion Comp",t:"b"},{g:"Ego Motion",k:"ego_motion_comp_gain_x",l:"Ego Comp Gain X",t:"n",s:0.001},{g:"Ego Motion",k:"ego_motion_comp_gain_y",l:"Ego Comp Gain Y",t:"n",s:0.001},{g:"Ego Motion",k:"ego_motion_error_gate_enable",l:"Ego Error Gate",t:"b"},{g:"Ego Motion",k:"ego_motion_error_gate_px",l:"Ego Gate Error (px)",t:"n",s:1,n:0},{g:"Ego Motion",k:"ego_motion_error_gate_normalize_by_box",l:"Ego Gate Normalize By Box",t:"b"},{g:"Ego Motion",k:"ego_motion_error_gate_norm_threshold",l:"Ego Gate Norm Threshold",t:"n",s:0.01,n:0},{g:"Ego Motion",k:"ego_motion_reset_on_switch",l:"Reset Ego On Switch",t:"b"},
{g:"Recoil & Engage",k:"legacy_recoil_output_enable",l:"Direct Legacy Recoil Output",t:"b"},{g:"Recoil & Engage",k:"recoil_compensation_y_rate_px_s",l:"Legacy Recoil Y Rate (px/s)",t:"n",s:1},{g:"Recoil & Engage",k:"recoil_compensation_y_px",l:"Legacy Recoil Y (px/cmd)",t:"n",s:0.1},{g:"Recoil & Engage",k:"recoil_virtual_aim_offset_enable",l:"Virtual Recoil Aim Offset",t:"b"},{g:"Recoil & Engage",k:"recoil_fallback_with_target_enable",l:"Recoil Fallback With Target",t:"b"},{g:"Recoil & Engage",k:"left_hold_engage_button",l:"F6 Engage Button",t:"s",o:[["rightkey","Right Key"],["leftkey","Left Key"],["x1","X1 Side Button"],["both","Left / Right / X1"]]},{g:"Recoil & Engage",k:"recoil_tune_fallback_ignore_mode_check",l:"F7 Ignore Mode Check",t:"b"},
{g:"Input & Suppression",k:"mouse_output_method",l:"Output Backend",t:"s",o:[["sendinput","SendInput"],["serial","Serial (CDC)"]]},{g:"Input & Suppression",k:"serial_mouse_port",l:"Serial Port",t:"x",serialOnly:true},{g:"Input & Suppression",k:"serial_mouse_baud",l:"Serial Baud",t:"n",s:1,n:1,serialOnly:true},{g:"Input & Suppression",k:"mouse_move_suppress_on_fire_enable",l:"Suppress Mouse Move While Firing",t:"b"},{g:"Input & Suppression",k:"mouse_move_suppress_on_fire_debug",l:"Mouse Suppression Debug",t:"b"},{g:"Input & Suppression",k:"sendinput_gain_x",l:"SendInput Gain X",t:"n",s:0.001},{g:"Input & Suppression",k:"sendinput_gain_y",l:"SendInput Gain Y",t:"n",s:0.001},{g:"Input & Suppression",k:"sendinput_max_step",l:"SendInput Max Step",t:"n",s:1,n:1},
{g:"F5 X1 Sequence",k:"side_button_key_sequence_use_right_click",l:"Step 1: Use Right Click",t:"b"},{g:"F5 X1 Sequence",k:"side_button_key_sequence_right_click_hold_ms",l:"Step 1: Right Click Hold (ms)",t:"n",s:0.001,n:0},{g:"F5 X1 Sequence",k:"side_button_key_sequence_use_left_click",l:"Step 2: Use Left Click",t:"b"},{g:"F5 X1 Sequence",k:"side_button_key_sequence_left_click_hold_ms",l:"Step 2: Left Click Hold (ms)",t:"n",s:0.001,n:0},{g:"F5 X1 Sequence",k:"side_button_key_sequence_use_key3",l:"Step 3: Use Key 3",t:"b"},{g:"F5 X1 Sequence",k:"side_button_key_sequence_key3_press_time_ms",l:"Step 3: Key 3 Hold (ms)",t:"n",s:0.001,n:0},{g:"F5 X1 Sequence",k:"side_button_key_sequence_use_key1",l:"Step 4: Use Key 1",t:"b"},{g:"F5 X1 Sequence",k:"side_button_key_sequence_key1_press_time_ms",l:"Step 4: Key 1 Hold (ms)",t:"n",s:0.001,n:0},{g:"F5 X1 Sequence",k:"side_button_key_sequence_loop_delay_ms",l:"Step 5: Wait Before Next Loop (ms)",t:"n",s:0.001,n:0}
];
F.splice(5,0,{g:"General",k:"capture_freeze_to_center_enable",l:"Freeze Capture Crop",t:"b"});
F.splice(6,0,{g:"Third Person",k:"third_person_mode_enable",l:"Third Person Crop Offset",t:"b"},{g:"Third Person",k:"third_person_offset_x_px",l:"Crop Offset X (px)",t:"n",s:1},{g:"Third Person",k:"third_person_offset_y_px",l:"Crop Offset Y (px)",t:"n",s:1});
)HTML"
        + R"HTML(const G=id=>document.getElementById(id),groups=G("groups"),runtime=G("runtime"),inputStatus=G("input-status"),recoilStatus=G("recoil-status"),recoilDebug=G("recoil-debug"),recoilMode=G("recoil-mode"),recoilProfile=G("recoil-profile"),message=G("message"),strategyNote=G("strategy-note"),form=G("form"),aimMode=G("aim-mode");
const toggleMode=G("toggle-mode"),toggleF5=G("toggle-f5"),toggleF6=G("toggle-f6"),toggleF7=G("toggle-f7"),toggleF8=G("toggle-f8");
const setMessage=t=>message.textContent=t;
function renderStrategyNote(strategy){const mode=String(strategy||"raw_delta");strategyNote.textContent=mode==="legacy_pid"?"Legacy PID keeps its dedicated controller path. Target Lead still applies when enabled, but Legacy PID ignores Velocity Beta, ego-motion compensation, anti-windup, derivative smoothing, output limit, and PID settle knobs.":mode==="predictive_pid"?"Predictive PID uses its own prediction and gains. Experimental Calibrated Control requires PID and Display Rate Servo enabled; it replaces those gains, Target Lead and Kalman servo with one calibrated rate. Human Motion adds a bounded acquisition curve using the Calibrated Human Motion settings. Optional calibrated features use Shared Human Motion Tuning; they do not replace the calibrated estimator or its display-rate output. Measure pixels per command count including backend gain and application sensitivity; recalibrate after changing either. Center Correction Time controls residual convergence, not sensitivity. Camera Response Delay aligns completed output with its later visible response; it also reserves time before the loss deadline.":"Raw/raw_delta use the modern PID + feedforward path, and Target Lead can add lock-gated aim-ahead on top.";}
function buildField(f){const w=document.createElement("div");w.className=f.t==="b"?"field toggle":"field";w.id=`field-${f.k}`;const l=document.createElement("label");l.htmlFor=f.k;l.textContent=f.l;w.appendChild(l);let i;if(f.t==="s"){i=document.createElement("select");for(const [v,t] of f.o){const o=document.createElement("option");o.value=v;o.textContent=t;i.appendChild(o);}}else{i=document.createElement("input");i.type=f.t==="b"?"checkbox":f.t==="x"?"text":"number";if(f.t==="n"){i.step="any";if(f.n!==undefined)i.min=String(f.n);if(f.x!==undefined)i.max=String(f.x);}}i.id=f.k;w.appendChild(i);return w;}
function buildFields(){groups.innerHTML="";const groupMap=new Map();for(const f of F){let groupGrid=groupMap.get(f.g);if(!groupGrid){const card=document.createElement("div");card.className="config-group";const title=document.createElement("h3");title.textContent=f.g;card.appendChild(title);if(f.g==="Calibrated Human Motion"){const note=document.createElement("p");note.textContent="Enable Human Motion adds a curve during acquisition when Calibrated Control is on. Curve progress follows the remaining distance; Acquisition Timeout only limits its lifetime. Optional timing, overshoot, drift, tremor and noise use the Shared Human Motion Tuning values below. They fade out after acquisition. Mean Sample Interval changes variation updates, while calibrated output stays at display rate. Fitts values are milliseconds: very small A/B values retain normal calibrated speed; larger values can slow acquisition up to 2x. The same master toggle selects SigmaDrift when Calibrated Control is off.";card.appendChild(note);}if(f.g==="Motion Continuity (Experimental)"){const note=document.createElement("p");note.textContent="Motion Stability requires Detection Dampening. Identity Matching also requires Motion Stability. These experimental settings improve fast-motion continuity but still show wrong-target regressions in combined disturbances.";card.appendChild(note);}groupGrid=document.createElement("div");groupGrid.className="group-grid";card.appendChild(groupGrid);groups.appendChild(card);groupMap.set(f.g,groupGrid);}groupGrid.appendChild(buildField(f));}}
function updateInputVisibility(){const serial=G("mouse_output_method")?.value==="serial";for(const f of F){if(f.serialOnly){const w=G(`field-${f.k}`);if(w)w.style.display=serial?"grid":"none";}}G("input-reconnect").style.display=serial?"inline-block":"none";}
function applyConfig(cfg){for(const f of F){const i=G(f.k);if(!i)continue;if(f.t==="b")i.checked=Boolean(cfg[f.k]);else if(cfg[f.k]!==undefined)i.value=cfg[f.k];}if(cfg.aim_mode!==undefined)aimMode.value=String(cfg.aim_mode);renderStrategyNote(cfg.tracking_strategy);updateInputVisibility();}
function applyRecoilConfig(cfg){recoilMode.value=String(cfg.recoil_mode??"legacy");recoilProfile.value=String(cfg.selected_recoil_profile_id??"");}
function renderToggleChip(node,label,on){node.textContent=`${label}: ${on?"ON":"OFF"}`;}
function renderModeToggles(s){aimMode.value=String(s.aim_mode??"head");toggleMode.textContent=`${s.mode_label||"OFF"}`;toggleF5.textContent=`${s.side_button_key_sequence_enabled?"ON":"OFF"}`;toggleF6.textContent=`${s.left_hold_engage?"ON":"OFF"}`;toggleF7.textContent=`${s.recoil_tune_fallback?"ON":"OFF"}`;toggleF8.textContent=`${s.triggerbot_enable?"ON":"OFF"}`;}
function renderRecoilStatus(s){const loaded=s.recoil_profile_loaded?"loaded":"not loaded";const name=s.selected_profile_name||s.selected_profile_id||"none";const err=s.recoil_error?` | error ${s.recoil_error}`:"";const hScale=s.recoil_horizontal_scale_factor ?? s.recoil_scale_factor ?? 0;const virtual=`virtual ${s.recoil_virtual_aim_offset_enable?"ON":"OFF"} ${s.recoil_virtual_active?"ACTIVE":"idle"} (${s.recoil_virtual_dx||0}, ${s.recoil_virtual_dy||0}) #${s.recoil_virtual_apply_count||0}`;recoilStatus.textContent=`Direct legacy ${s.legacy_recoil_output_enable?"ON":"OFF"} | F7 ${s.recoil_enabled?"ON":"OFF"} | mode ${s.recoil_mode} | ${virtual} | profile ${name} (${loaded}) | shot ${s.recoil_shot_index}/${s.recoil_shot_count} | scale V/H ${Number(s.recoil_scale_factor||0).toFixed(3)} / ${Number(hScale).toFixed(3)} | interval ${s.recoil_fire_interval_ms||0}ms${err}`;recoilDebug.textContent=`debug ${s.recoil_debug_state||"idle"} | mode-toggle ${s.recoil_mode_active?"ON":"OFF"} | F6 ${s.recoil_hold_engage_toggle?"ON":"OFF"} | ignore-mode ${s.recoil_ignore_mode_check?"ON":"OFF"} | trigger ${s.recoil_trigger_pressed?"DOWN":"UP"} | left ${s.recoil_left_pressed?"DOWN":"UP"} | x1 ${s.recoil_x1_pressed?"DOWN":"UP"} | spray ${s.recoil_spray_active?"ACTIVE":"IDLE"} | virtual aim ${s.recoil_virtual_active?"ACTIVE":"idle"} (${s.recoil_virtual_dx||0}, ${s.recoil_virtual_dy||0}) | scheduled (${s.recoil_scheduled_dx||0}, ${s.recoil_scheduled_dy||0}) | direct fallback last applied (${s.recoil_last_applied_dx||0}, ${s.recoil_last_applied_dy||0}) @ shot ${s.recoil_last_applied_shot_index||0} | applied count ${s.recoil_apply_count||0}`;}
function renderStatus(s){const settle=s.target_found?`${s.pid_settled?"settled":"gating"} ${Number(s.pid_settle_error_metric_px||0).toFixed(1)}/${Number(s.pid_settle_threshold_px||0).toFixed(1)}`:"n/a";const damp=s.detection_dampening_ready?`damp ready ${Number(s.detection_dampening_streak||0)}/${Number(s.detection_dampening_required_frames||0)}`:`damp waiting ${Number(s.detection_dampening_streak||0)}/${Number(s.detection_dampening_required_frames||0)}`;const lead=s.lead_active?`lead ${Number(s.lead_time_ms||0).toFixed(1)}ms`:"lead off";const pred=`pred ${Number(s.predictive_pid_latency_ms||0).toFixed(1)}/${Number(s.predictive_pid_horizon_ms||0).toFixed(1)}ms dz ${s.predictive_pid_deadzone_active?"ON":"OFF"}`;const kalman=s.kalman_prediction_enable?`kalman ${s.kalman_active?"ON":"idle"} r ${Number(s.kalman_residual_px||0).toFixed(1)}/${Number(s.kalman_max_residual_px||0).toFixed(1)} age ${Number(s.kalman_prediction_age_ms||0).toFixed(1)}ms drop ${Number(s.kalman_predicted_only_frames||0)} snap ${Number(s.kalman_snap_count||0)}`:"kalman off";const assoc=s.target_association_enable?`assoc id ${s.target_association_active_id??-1} ${s.target_association_missing?"missing":s.target_association_locked?"locked":"idle"} tracks ${s.target_association_track_count||0} switches ${s.target_association_switch_count||0}`:"assoc off";const cropMode=s.capture_freeze_to_center_enable?"center":"follow";const crop=s.adaptive_capture_crop_active?`crop ${cropMode} ${Number(s.adaptive_capture_crop_size||0)}px`:`crop ${cropMode} fixed`;const third=s.third_person_offset_active?`third-person crop (${s.third_person_effective_offset_x_px||0}, ${s.third_person_effective_offset_y_px||0})`:"third-person crop off";const suppressCount=Number(s.mouse_move_suppress_count||0);const suppress=!s.mouse_move_suppress_on_fire_enable?"mouse-block off":s.mouse_move_suppress_supported?(s.mouse_move_suppress_active?`mouse-block ON #${suppressCount}`:`mouse-block idle #${suppressCount}`):"mouse-block unsupported";const recoilPath=s.recoil_virtual_aim_offset_enable?`virtual-recoil ${s.recoil_virtual_active?"ACTIVE":"idle"} (${s.recoil_virtual_dx||0}, ${s.recoil_virtual_dy||0})`:"virtual-recoil off";const mouse=s.mouse_output_method==="serial"?`Serial ${s.mouse_output_status||"disconnected"}`:"SendInput ready";inputStatus.textContent=`Mouse output: ${mouse}. Movement uses the selected backend; clicks use SendInput.${s.serial_mouse_error?` Error: ${s.serial_mouse_error}`:""}`;runtime.textContent=`Runtime ${s.running?"running":"stopped"} | mode ${s.mode_label} | aim ${s.aim_mode_label||s.aimmode_label} | input ${mouse} | preview ${s.debug_preview_enable?"ON":"OFF"} | overlay ${s.debug_overlay_enable?"ON":"OFF"} | F8 ${s.triggerbot_enable?"ON":"OFF"} | ${crop} | ${third} | ${damp} | ${suppress} | recoil ${s.recoil_mode} | ${recoilPath} | profile ${s.selected_profile_name||s.selected_profile_id||"none"} | target ${s.target_found?"locked":"none"} | speed ${Number(s.target_speed).toFixed(1)} | ${lead} | human ${s.human_motion_mode||"off"}${s.calibrated_human_curve_active?" shaping":""} | ${pred} | ${kalman} | ${assoc} | settle ${settle} | cmd (${s.aim_dx}, ${s.aim_dy})`;renderStrategyNote(s.tracking_strategy);renderModeToggles(s);renderRecoilStatus(s);}
function collectPayload(){const out={};for(const f of F){const i=G(f.k);if(!i)continue;out[f.k]=f.t==="b"?Boolean(i.checked):(f.t==="s"||f.t==="x")?String(i.value):Number(i.value);}return out;}
const collectRecoilPayload=()=>({recoil_mode:String(recoilMode.value),selected_recoil_profile_id:String(recoilProfile.value||"")});
function renderProfiles(profiles,selectedId){const want=String(selectedId??recoilProfile.value??"");recoilProfile.innerHTML="";const empty=document.createElement("option");empty.value="";empty.textContent="No profile selected";recoilProfile.appendChild(empty);for(const p of profiles||[]){const o=document.createElement("option");o.value=String(p.id);o.textContent=p.valid?`${p.name} (${p.shot_count} shots)`:`${p.name} [invalid]`;o.disabled=!p.valid;recoilProfile.appendChild(o);}recoilProfile.value=want;if(recoilProfile.value!==want)recoilProfile.value="";}
async function requestJson(path,options={}){const res=await fetch(path,options);const data=await res.json();if(!res.ok)throw new Error(data.error||`HTTP ${res.status}`);return data;}
async function loadRecoil(){const p=await requestJson("/api/recoil");applyRecoilConfig(p.config);renderProfiles(p.profiles,p.config.selected_recoil_profile_id);renderRecoilStatus(p.status);}
async function loadAll(){const p=await requestJson("/api/pid");applyConfig(p.config);renderStatus(p.status);await loadRecoil();setMessage("Loaded runtime values.");}
)HTML"
        + R"HTML(async function refreshStatus(){try{renderStatus((await requestJson("/api/pid/status")).status);}catch(err){runtime.textContent=err.message;}}
form.addEventListener("submit",async e=>{e.preventDefault();try{const p=await requestJson("/api/pid",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(collectPayload())});applyConfig(p.config);renderStatus(p.status);setMessage("Applied runtime changes.");}catch(err){setMessage(err.message);}});
aimMode.addEventListener("change",async()=>{try{const p=await requestJson("/api/pid",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({aim_mode:String(aimMode.value)})});applyConfig(p.config);renderStatus(p.status);setMessage("Applied aim mode.");}catch(err){setMessage(err.message);}});
G("reload").addEventListener("click",()=>loadAll().catch(err=>setMessage(err.message)));
G("reset").addEventListener("click",async()=>{try{renderStatus((await requestJson("/api/pid/reset",{method:"POST"})).status);setMessage("PID reset requested.");}catch(err){setMessage(err.message);}});
G("input-reconnect").addEventListener("click",async()=>{try{const p=await requestJson("/api/input/reconnect",{method:"POST"});renderStatus(p.status);setMessage("Serial reconnect requested.");}catch(err){setMessage(err.message);}});
G("recoil-apply").addEventListener("click",async()=>{try{const p=await requestJson("/api/recoil",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(collectRecoilPayload())});applyRecoilConfig(p.config);renderProfiles(p.profiles,p.config.selected_recoil_profile_id);renderRecoilStatus(p.status);setMessage("Applied recoil profile selection.");}catch(err){setMessage(err.message);}});
G("recoil-refresh").addEventListener("click",async()=>{try{renderProfiles((await requestJson("/api/recoil/profiles")).profiles,recoilProfile.value);setMessage("Reloaded recoil profiles.");}catch(err){setMessage(err.message);}});
buildFields();G("mouse_output_method").addEventListener("change",updateInputVisibility);loadAll().catch(err=>setMessage(err.message));window.setInterval(refreshStatus,1000);
</script></main></body></html>)HTML";
}

bool applyRuntimePatch(const std::string& body, RuntimeConfig& cfg, std::string& error) {
    const json payload = json::parse(body, nullptr, false);
    if (payload.is_discarded() || !payload.is_object()) {
        error = "Request body must be a JSON object.";
        return false;
    }
    if (const auto it = payload.find("mouse_output_method"); it != payload.end()) {
        if (!it->is_string()) {
            error = "mouse_output_method must be a string.";
            return false;
        }
        const std::string value = it->get<std::string>();
        if (value != "sendinput" && value != "serial") {
            error = "mouse_output_method must be 'sendinput' or 'serial'.";
            return false;
        }
        cfg.mouse_output_method = parseMouseOutputMethod(value);
    }
    if (const auto it = payload.find("serial_mouse_port"); it != payload.end()) {
        if (!it->is_string() || it->get<std::string>().empty()) {
            error = "serial_mouse_port must be a non-empty string.";
            return false;
        }
        cfg.serial_mouse_port = it->get<std::string>();
    }
    if (const auto it = payload.find("serial_mouse_baud"); it != payload.end()) {
        if (!it->is_number_integer()) {
            error = "serial_mouse_baud must be a positive integer.";
            return false;
        }
        const auto value = it->get<long long>();
        if (value <= 0 || value > std::numeric_limits<int>::max()) {
            error = "serial_mouse_baud must be a positive 32-bit integer.";
            return false;
        }
        cfg.serial_mouse_baud = static_cast<int>(value);
    }
    if (const auto value = extractJsonBool(body, "pid_enable"); value.has_value()) cfg.pid_enable = *value;
    if (const auto value = extractJsonBool(body, "tracking_enabled"); value.has_value()) cfg.tracking_enabled = *value;
    if (const auto value = extractJsonBool(body, "debug_preview_enable"); value.has_value()) cfg.debug_preview_enable = *value;
    if (const auto value = extractJsonBool(body, "debug_overlay_enable"); value.has_value()) cfg.debug_overlay_enable = *value;
    if (const auto value = extractJsonString(body, "aim_mode"); value.has_value()) cfg.aim_mode = parseAimMode(*value);
    if (const auto value = extractJsonNumber(body, "capture_cached_timeout_ms"); value.has_value()) {
        cfg.capture_cached_timeout_ms = std::max(0.0, *value);
    }
    if (const auto value = extractJsonBool(body, "async_gpu_capture_fresh_only_enable"); value.has_value()) {
        cfg.async_gpu_capture_fresh_only_enable = *value;
    }
    if (const auto value = extractJsonBool(body, "tensorrt_inline_fresh_only_enable"); value.has_value()) {
        cfg.tensorrt_inline_fresh_only_enable = *value;
    }
    if (const auto value = extractJsonBool(body, "capture_freeze_to_center_enable"); value.has_value()) {
        cfg.capture_freeze_to_center_enable = *value;
    }
    if (const auto value = extractJsonBool(body, "third_person_mode_enable"); value.has_value()) {
        cfg.third_person_mode_enable = *value;
    }
    if (const auto value = extractJsonNumber(body, "third_person_offset_x_px"); value.has_value()) {
        cfg.third_person_offset_x_px = static_cast<int>(std::lround(*value));
    }
    if (const auto value = extractJsonNumber(body, "third_person_offset_y_px"); value.has_value()) {
        cfg.third_person_offset_y_px = static_cast<int>(std::lround(*value));
    }
    if (const auto value = extractJsonBool(body, "adaptive_capture_crop_enable"); value.has_value()) {
        cfg.adaptive_capture_crop_enable = *value;
    }
    if (const auto value = extractJsonNumber(body, "adaptive_capture_crop_min_size"); value.has_value()) {
        cfg.adaptive_capture_crop_min_size = std::max(1, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonNumber(body, "adaptive_capture_crop_search_size"); value.has_value()) {
        cfg.adaptive_capture_crop_search_size = std::max(1, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonNumber(body, "adaptive_capture_crop_max_size"); value.has_value()) {
        cfg.adaptive_capture_crop_max_size = std::max(1, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonNumber(body, "adaptive_capture_crop_target_box_input_px"); value.has_value()) {
        cfg.adaptive_capture_crop_target_box_input_px = std::max(1.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "adaptive_capture_crop_smoothing_alpha"); value.has_value()) {
        cfg.adaptive_capture_crop_smoothing_alpha = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    }
    if (const auto value = extractJsonNumber(body, "adaptive_capture_crop_edge_margin_ratio"); value.has_value()) {
        cfg.adaptive_capture_crop_edge_margin_ratio = clamp(static_cast<float>(*value), 0.0F, 0.49F);
    }
    if (const auto value = extractJsonNumber(body, "adaptive_capture_crop_step_px"); value.has_value()) {
        cfg.adaptive_capture_crop_step_px = std::max(1, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonBool(body, "display_rate_servo_enable"); value.has_value()) {
        cfg.display_rate_servo_enable = *value;
    }
    if (const auto value = extractJsonNumber(body, "display_rate_servo_hz"); value.has_value()) {
        cfg.display_rate_servo_hz = std::max(0.0, *value);
    }
    if (const auto value = extractJsonNumber(body, "display_rate_servo_max_target_age_ms"); value.has_value()) {
        cfg.display_rate_servo_max_target_age_ms = std::max(0.0, *value);
    }
    if (const auto value = extractJsonBool(body, "detection_dampening_enable"); value.has_value()) {
        cfg.detection_dampening_enable = *value;
    }
    if (const auto value = extractJsonBool(body, "motion_stability_enable"); value.has_value()) cfg.motion_stability_enable = *value;
    if (const auto value = extractJsonBool(body, "motion_identity_enable"); value.has_value()) cfg.motion_identity_enable = *value;
    if (const auto value = extractJsonNumber(body, "motion_max_speed_px_s"); value.has_value()) cfg.motion_max_speed_px_s = std::max(0.01F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "motion_residual_scale"); value.has_value()) cfg.motion_residual_scale = std::max(0.01F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "motion_confirmation_window_ms"); value.has_value()) cfg.motion_confirmation_window_ms = std::max(0.01F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "motion_prediction_timeout_ms"); value.has_value()) cfg.motion_prediction_timeout_ms = std::max(0.01F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "motion_match_margin"); value.has_value()) cfg.motion_match_margin = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "motion_prediction_max_displacement_px"); value.has_value()) cfg.motion_prediction_max_displacement_px = std::max(0.01F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "command_max_observation_age_ms"); value.has_value()) cfg.command_max_observation_age_ms = std::max(0.01F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "detection_dampening_stable_frames"); value.has_value()) {
        cfg.detection_dampening_stable_frames = std::max(1, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonNumber(body, "body_y_ratio"); value.has_value()) cfg.body_y_ratio = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "head_x_ratio"); value.has_value()) cfg.head_x_ratio = static_cast<float>(*value);
    if (const auto value = extractJsonNumber(body, "head_y_ratio"); value.has_value()) cfg.head_y_ratio = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonString(body, "tracking_strategy"); value.has_value()) cfg.tracking_strategy = parseTrackingStrategy(*value);
    if (const auto value = extractJsonNumber(body, "tracking_velocity_alpha"); value.has_value()) cfg.tracking_velocity_alpha = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    if (const auto value = extractJsonNumber(body, "kp"); value.has_value()) cfg.kp = static_cast<float>(*value);
    if (const auto value = extractJsonNumber(body, "ki"); value.has_value()) cfg.ki = static_cast<float>(*value);
    if (const auto value = extractJsonNumber(body, "kd"); value.has_value()) cfg.kd = static_cast<float>(*value);
    if (const auto value = extractJsonNumber(body, "integral_limit"); value.has_value()) cfg.integral_limit = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "anti_windup_gain"); value.has_value()) cfg.anti_windup_gain = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    if (const auto value = extractJsonNumber(body, "derivative_alpha"); value.has_value()) cfg.derivative_alpha = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    if (const auto value = extractJsonNumber(body, "output_limit"); value.has_value()) cfg.output_limit = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonBool(body, "pid_settle_enable"); value.has_value()) cfg.pid_settle_enable = *value;
    if (const auto value = extractJsonNumber(body, "pid_settle_error_px"); value.has_value()) cfg.pid_settle_error_px = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "pid_settle_threshold_min_scale"); value.has_value()) {
        cfg.pid_settle_threshold_min_scale = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "pid_settle_threshold_max_scale"); value.has_value()) {
        cfg.pid_settle_threshold_max_scale = std::max(cfg.pid_settle_threshold_min_scale, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "pid_settle_stable_frames"); value.has_value()) {
        cfg.pid_settle_stable_frames = std::max(1, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonNumber(body, "pid_settle_error_delta_px"); value.has_value()) {
        cfg.pid_settle_error_delta_px = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "pid_settle_pre_output_scale"); value.has_value()) {
        cfg.pid_settle_pre_output_scale = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    }
    cfg.pid_settle_threshold_max_scale = std::max(cfg.pid_settle_threshold_max_scale, cfg.pid_settle_threshold_min_scale);
    if (const auto value = extractJsonNumber(body, "legacy_pid_lock_error_px"); value.has_value()) {
        cfg.legacy_pid_lock_error_px = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "legacy_pid_speed_multiplier"); value.has_value()) {
        cfg.legacy_pid_speed_multiplier = static_cast<float>(*value);
    }
    if (const auto value = extractJsonNumber(body, "legacy_pid_threshold_min_scale"); value.has_value()) {
        cfg.legacy_pid_threshold_min_scale = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "legacy_pid_threshold_max_scale"); value.has_value()) {
        cfg.legacy_pid_threshold_max_scale = std::max(cfg.legacy_pid_threshold_min_scale, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "legacy_pid_transition_sharpness"); value.has_value()) {
        cfg.legacy_pid_transition_sharpness = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "legacy_pid_transition_midpoint"); value.has_value()) {
        cfg.legacy_pid_transition_midpoint = static_cast<float>(*value);
    }
    if (const auto value = extractJsonNumber(body, "legacy_pid_stable_frames"); value.has_value()) {
        cfg.legacy_pid_stable_frames = std::max(1, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonNumber(body, "legacy_pid_error_delta_px"); value.has_value()) {
        cfg.legacy_pid_error_delta_px = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "legacy_pid_prelock_scale"); value.has_value()) {
        cfg.legacy_pid_prelock_scale = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    }
    cfg.legacy_pid_threshold_max_scale = std::max(cfg.legacy_pid_threshold_max_scale, cfg.legacy_pid_threshold_min_scale);
    if (const auto value = extractJsonBool(body, "calibrated_control_enable"); value.has_value()) cfg.calibrated_control_enable = *value;
    for (const auto& [key, destination] : {
        std::pair{"calibrated_human_fitts_enable", &cfg.calibrated_human_fitts_enable},
        std::pair{"calibrated_human_overshoot_enable", &cfg.calibrated_human_overshoot_enable},
        std::pair{"calibrated_human_drift_enable", &cfg.calibrated_human_drift_enable},
        std::pair{"calibrated_human_tremor_enable", &cfg.calibrated_human_tremor_enable},
        std::pair{"calibrated_human_noise_enable", &cfg.calibrated_human_noise_enable}}) {
        if (const auto it = payload.find(key); it != payload.end()) {
            if (!it->is_boolean()) { error = std::string(key) + " must be a boolean."; return false; }
            *destination = it->get<bool>();
        }
    }
    for (const auto& field : std::array<std::tuple<const char*, float*, double, double>, 3>{
        {{"calibrated_human_curve_scale", &cfg.calibrated_human_curve_scale, 0, .15},
         {"calibrated_human_duration_ms", &cfg.calibrated_human_duration_ms, 120, 400},
         {"calibrated_human_max_offset_px", &cfg.calibrated_human_max_offset_px, 0, 12}}}) {
        const auto& [key, destination, low, high] = field;
        if (const auto it = payload.find(key); it != payload.end()) {
            if (!it->is_number() || !std::isfinite(it->get<double>()) ||
                it->get<double>() < low || it->get<double>() > high) {
                error = std::string(key) + " is outside its supported range.";
                return false;
            }
            *destination = it->get<float>();
        }
    }
    if(const auto it=payload.find("calibrated_response_delay_ms");it!=payload.end()) {
        if(!it->is_number() || !std::isfinite(it->get<double>()) || it->get<double>()<0 || it->get<double>()>50) {
            error="calibrated_response_delay_ms must be between 0 and 50.";return false;
        }
        cfg.calibrated_response_delay_ms=it->get<float>();
    }
    for (const auto& field : {std::pair{"calibrated_pixels_per_count_x", &cfg.calibrated_pixels_per_count_x},
                              std::pair{"calibrated_pixels_per_count_y", &cfg.calibrated_pixels_per_count_y},
                              std::pair{"calibrated_response_time_s", &cfg.calibrated_response_time_s}}) {
        if (const auto it = payload.find(field.first); it != payload.end()) {
            const bool response = field.second == &cfg.calibrated_response_time_s;
            if (!it->is_number() || !std::isfinite(it->get<double>())
                || it->get<double>() < (response ? .02 : .001) || it->get<double>() > (response ? 1 : 100)) {
                error = std::string(field.first) + " is outside its supported range.";
                return false;
            }
            *field.second = it->get<float>();
        }
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_kp"); value.has_value()) cfg.predictive_pid_kp = static_cast<float>(*value);
    if (const auto value = extractJsonNumber(body, "predictive_pid_ki"); value.has_value()) cfg.predictive_pid_ki = static_cast<float>(*value);
    if (const auto value = extractJsonNumber(body, "predictive_pid_kd"); value.has_value()) cfg.predictive_pid_kd = static_cast<float>(*value);
    if (const auto value = extractJsonNumber(body, "predictive_pid_pred_weight_x"); value.has_value()) {
        cfg.predictive_pid_pred_weight_x = static_cast<float>(*value);
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_pred_weight_y"); value.has_value()) {
        cfg.predictive_pid_pred_weight_y = static_cast<float>(*value);
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_init_scale"); value.has_value()) {
        cfg.predictive_pid_init_scale = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_ramp_time_s"); value.has_value()) {
        cfg.predictive_pid_ramp_time_s = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_integral_limit"); value.has_value()) {
        cfg.predictive_pid_integral_limit = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_derivative_limit"); value.has_value()) {
        cfg.predictive_pid_derivative_limit = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_output_limit"); value.has_value()) {
        cfg.predictive_pid_output_limit = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_velocity_alpha"); value.has_value()) {
        cfg.predictive_pid_velocity_alpha = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_acceleration_alpha"); value.has_value()) {
        cfg.predictive_pid_acceleration_alpha = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_max_velocity_px_s"); value.has_value()) {
        cfg.predictive_pid_max_velocity_px_s = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_max_acceleration_px_s"); value.has_value()) {
        cfg.predictive_pid_max_acceleration_px_s = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_reverse_gate_px"); value.has_value()) {
        cfg.predictive_pid_reverse_gate_px = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_reverse_scale"); value.has_value()) {
        cfg.predictive_pid_reverse_scale = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_prediction_error_scale"); value.has_value()) {
        cfg.predictive_pid_prediction_error_scale = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_prediction_min_px"); value.has_value()) {
        cfg.predictive_pid_prediction_min_px = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_prediction_max_px"); value.has_value()) {
        cfg.predictive_pid_prediction_max_px = std::max(cfg.predictive_pid_prediction_min_px, static_cast<float>(*value));
    }
    cfg.predictive_pid_prediction_max_px = std::max(cfg.predictive_pid_prediction_max_px, cfg.predictive_pid_prediction_min_px);
    if (const auto value = extractJsonBool(body, "predictive_pid_latency_comp_enable"); value.has_value()) {
        cfg.predictive_pid_latency_comp_enable = *value;
    }
    if (const auto value = extractJsonBool(body, "predictive_pid_latency_auto_enable"); value.has_value()) {
        cfg.predictive_pid_latency_auto_enable = *value;
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_latency_bias_s"); value.has_value()) {
        cfg.predictive_pid_latency_bias_s = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_latency_max_s"); value.has_value()) {
        cfg.predictive_pid_latency_max_s = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonBool(body, "predictive_pid_deadzone_enable"); value.has_value()) {
        cfg.predictive_pid_deadzone_enable = *value;
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_deadzone_enter_px"); value.has_value()) {
        cfg.predictive_pid_deadzone_enter_px = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_deadzone_exit_px"); value.has_value()) {
        cfg.predictive_pid_deadzone_exit_px = std::max(cfg.predictive_pid_deadzone_enter_px, static_cast<float>(*value));
    }
    cfg.predictive_pid_deadzone_exit_px = std::max(cfg.predictive_pid_deadzone_exit_px, cfg.predictive_pid_deadzone_enter_px);
    if (const auto value = extractJsonNumber(body, "predictive_pid_deadzone_enter_ratio"); value.has_value()) {
        cfg.predictive_pid_deadzone_enter_ratio = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_deadzone_exit_ratio"); value.has_value()) {
        cfg.predictive_pid_deadzone_exit_ratio = std::max(
            cfg.predictive_pid_deadzone_enter_ratio,
            clamp(static_cast<float>(*value), 0.0F, 1.0F));
    }
    cfg.predictive_pid_deadzone_exit_ratio = std::max(
        cfg.predictive_pid_deadzone_exit_ratio,
        cfg.predictive_pid_deadzone_enter_ratio);
    if (const auto value = extractJsonBool(body, "predictive_pid_human_motion_enable"); value.has_value()) {
        cfg.predictive_pid_human_motion_enable = *value;
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_human_fitts_a_ms"); value.has_value()) {
        cfg.predictive_pid_human_fitts_a_ms = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_human_fitts_b_ms"); value.has_value()) {
        cfg.predictive_pid_human_fitts_b_ms = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_human_target_width_px"); value.has_value()) {
        cfg.predictive_pid_human_target_width_px = std::max(1.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_human_overshoot_probability"); value.has_value()) {
        cfg.predictive_pid_human_overshoot_probability = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_human_curvature_scale"); value.has_value()) {
        cfg.predictive_pid_human_curvature_scale = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_human_ou_sigma"); value.has_value()) {
        cfg.predictive_pid_human_ou_sigma = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_human_tremor_amplitude_px"); value.has_value()) {
        cfg.predictive_pid_human_tremor_amplitude_px = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_human_signal_noise"); value.has_value()) {
        cfg.predictive_pid_human_signal_noise = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "predictive_pid_human_sample_interval_ms"); value.has_value()) {
        cfg.predictive_pid_human_sample_interval_ms = std::max(0.1F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "sticky_bias_px"); value.has_value()) cfg.sticky_bias_px = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonBool(body, "target_association_enable"); value.has_value()) cfg.target_association_enable = *value;
    if (const auto value = extractJsonNumber(body, "target_association_min_iou"); value.has_value()) {
        cfg.target_association_min_iou = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    }
    if (const auto value = extractJsonNumber(body, "target_association_max_distance_px"); value.has_value()) {
        cfg.target_association_max_distance_px = std::max(1.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_association_speed_distance_gain"); value.has_value()) {
        cfg.target_association_speed_distance_gain = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_association_iou_weight"); value.has_value()) {
        cfg.target_association_iou_weight = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_association_distance_weight"); value.has_value()) {
        cfg.target_association_distance_weight = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_association_confidence_weight"); value.has_value()) {
        cfg.target_association_confidence_weight = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_association_same_class_bonus"); value.has_value()) {
        cfg.target_association_same_class_bonus = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_association_locked_bonus"); value.has_value()) {
        cfg.target_association_locked_bonus = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_association_min_match_score"); value.has_value()) {
        cfg.target_association_min_match_score = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_association_lock_hold_frames"); value.has_value()) {
        cfg.target_association_lock_hold_frames = std::max(0, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonBool(body, "target_association_hybrid_class_switch_enable"); value.has_value()) {
        cfg.target_association_hybrid_class_switch_enable = *value;
    }
    if (const auto value = extractJsonNumber(body, "target_association_hybrid_class_switch_distance_px"); value.has_value()) {
        cfg.target_association_hybrid_class_switch_distance_px = std::max(1.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonBool(body, "target_guard_enable"); value.has_value()) cfg.target_guard_enable = *value;
    if (const auto value = extractJsonNumber(body, "target_guard_commit_frames"); value.has_value()) {
        cfg.target_guard_commit_frames = std::max(1, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonNumber(body, "target_guard_hold_frames"); value.has_value()) {
        cfg.target_guard_hold_frames = std::max(0, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonNumber(body, "target_guard_window_scale"); value.has_value()) {
        cfg.target_guard_window_scale = std::max(0.1F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_guard_min_window_px"); value.has_value()) {
        cfg.target_guard_min_window_px = std::max(1, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonBool(body, "target_lead_enable"); value.has_value()) cfg.target_lead_enable = *value;
    if (const auto value = extractJsonNumber(body, "target_lead_commit_frames"); value.has_value()) {
        cfg.target_lead_commit_frames = std::max(1, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonBool(body, "target_lead_auto_latency_enable"); value.has_value()) {
        cfg.target_lead_auto_latency_enable = *value;
    }
    if (const auto value = extractJsonNumber(body, "target_lead_max_time_s"); value.has_value()) {
        cfg.target_lead_max_time_s = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_lead_min_speed_px_s"); value.has_value()) {
        cfg.target_lead_min_speed_px_s = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_lead_max_offset_box_scale"); value.has_value()) {
        cfg.target_lead_max_offset_box_scale = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "target_lead_smoothing_alpha"); value.has_value()) {
        cfg.target_lead_smoothing_alpha = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    }
    if (const auto value = extractJsonNumber(body, "prediction_time"); value.has_value()) cfg.prediction_time = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "target_max_lost_frames"); value.has_value()) cfg.target_max_lost_frames = std::max(1, static_cast<int>(std::lround(*value)));
    if (const auto value = extractJsonNumber(body, "target_prediction_timeout_ms"); value.has_value()) cfg.target_prediction_timeout_ms = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "model_conf"); value.has_value()) cfg.model_conf = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    if (const auto value = extractJsonNumber(body, "detection_min_conf"); value.has_value()) cfg.detection_min_conf = clamp(static_cast<float>(*value), 0.0F, 1.0F);
    if (const auto value = extractJsonNumber(body, "detection_box_scale"); value.has_value()) {
        cfg.detection_box_scale = clamp(static_cast<float>(*value), 0.05F, 2.0F);
    }
    if (const auto value = extractJsonBool(body, "kalman_prediction_enable"); value.has_value()) {
        cfg.kalman_prediction_enable = *value;
    }
    if (const auto value = extractJsonNumber(body, "kalman_process_noise"); value.has_value()) {
        cfg.kalman_process_noise = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "kalman_measurement_noise"); value.has_value()) {
        cfg.kalman_measurement_noise = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonBool(body, "ego_motion_comp_enable"); value.has_value()) cfg.ego_motion_comp_enable = *value;
    if (const auto value = extractJsonNumber(body, "ego_motion_comp_gain_x"); value.has_value()) cfg.ego_motion_comp_gain_x = static_cast<float>(*value);
    if (const auto value = extractJsonNumber(body, "ego_motion_comp_gain_y"); value.has_value()) cfg.ego_motion_comp_gain_y = static_cast<float>(*value);
    if (const auto value = extractJsonBool(body, "ego_motion_error_gate_enable"); value.has_value()) cfg.ego_motion_error_gate_enable = *value;
    if (const auto value = extractJsonNumber(body, "ego_motion_error_gate_px"); value.has_value()) cfg.ego_motion_error_gate_px = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonBool(body, "ego_motion_error_gate_normalize_by_box"); value.has_value()) cfg.ego_motion_error_gate_normalize_by_box = *value;
    if (const auto value = extractJsonNumber(body, "ego_motion_error_gate_norm_threshold"); value.has_value()) cfg.ego_motion_error_gate_norm_threshold = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonBool(body, "ego_motion_reset_on_switch"); value.has_value()) cfg.ego_motion_reset_on_switch = *value;
    if (const auto value = extractJsonString(body, "recoil_mode"); value.has_value()) cfg.recoil_mode = parseRecoilMode(*value);
    if (const auto value = extractJsonString(body, "selected_recoil_profile_id"); value.has_value()) cfg.selected_recoil_profile_id = *value;
    if (const auto value = extractJsonBool(body, "recoil_virtual_aim_offset_enable"); value.has_value()) {
        cfg.recoil_virtual_aim_offset_enable = *value;
    }
    if (const auto value = extractJsonBool(body, "recoil_fallback_with_target_enable"); value.has_value()) {
        cfg.recoil_fallback_with_target_enable = *value;
    }
    if (const auto value = extractJsonBool(body, "triggerbot_enable"); value.has_value()) cfg.triggerbot_enable = *value;
    if (const auto value = extractJsonNumber(body, "triggerbot_arm_scale_x"); value.has_value()) {
        cfg.triggerbot_arm_scale_x = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "triggerbot_arm_scale_y"); value.has_value()) {
        cfg.triggerbot_arm_scale_y = std::max(0.0F, static_cast<float>(*value));
    }
    if (const auto value = extractJsonNumber(body, "triggerbot_arm_min_x_px"); value.has_value()) {
        cfg.triggerbot_arm_min_x_px = std::max(0, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonNumber(body, "triggerbot_arm_min_y_px"); value.has_value()) {
        cfg.triggerbot_arm_min_y_px = std::max(0, static_cast<int>(std::lround(*value)));
    }
    if (const auto value = extractJsonNumber(body, "triggerbot_click_hold_s"); value.has_value()) cfg.triggerbot_click_hold_s = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonNumber(body, "triggerbot_click_cooldown_s"); value.has_value()) cfg.triggerbot_click_cooldown_s = std::max(0.0F, static_cast<float>(*value));
    if (const auto value = extractJsonBool(body, "mouse_move_suppress_on_fire_enable"); value.has_value()) {
        cfg.mouse_move_suppress_on_fire_enable = *value;
    }
    if (const auto value = extractJsonBool(body, "mouse_move_suppress_on_fire_debug"); value.has_value()) {
        cfg.mouse_move_suppress_on_fire_debug = *value;
    }
    if (const auto value = extractJsonBool(body, "side_button_key_sequence_use_key3"); value.has_value()) {
        cfg.side_button_key_sequence_use_key3 = *value;
    }
    if (const auto value = extractJsonNumber(body, "side_button_key_sequence_key3_press_time_ms"); value.has_value()) {
        cfg.side_button_key_sequence_key3_press_time_ms = std::max(0.0, *value);
    }
    if (const auto value = extractJsonBool(body, "side_button_key_sequence_use_key1"); value.has_value()) {
        cfg.side_button_key_sequence_use_key1 = *value;
    }
    if (const auto value = extractJsonNumber(body, "side_button_key_sequence_key1_press_time_ms"); value.has_value()) {
        cfg.side_button_key_sequence_key1_press_time_ms = std::max(0.0, *value);
    }
    if (const auto value = extractJsonBool(body, "side_button_key_sequence_use_right_click"); value.has_value()) {
        cfg.side_button_key_sequence_use_right_click = *value;
    }
    if (const auto value = extractJsonNumber(body, "side_button_key_sequence_right_click_hold_ms"); value.has_value()) {
        cfg.side_button_key_sequence_right_click_hold_ms = std::max(0.0, *value);
    }
    if (const auto value = extractJsonBool(body, "side_button_key_sequence_use_left_click"); value.has_value()) {
        cfg.side_button_key_sequence_use_left_click = *value;
    }
    if (const auto value = extractJsonNumber(body, "side_button_key_sequence_left_click_hold_ms"); value.has_value()) {
        cfg.side_button_key_sequence_left_click_hold_ms = std::max(0.0, *value);
    }
    if (const auto value = extractJsonNumber(body, "side_button_key_sequence_loop_delay_ms"); value.has_value()) {
        cfg.side_button_key_sequence_loop_delay_ms = std::max(0.0, *value);
    }
    if (const auto value = extractJsonBool(body, "legacy_recoil_output_enable"); value.has_value()) cfg.legacy_recoil_output_enable = *value;
    if (const auto value = extractJsonNumber(body, "recoil_compensation_y_rate_px_s"); value.has_value()) cfg.recoil_compensation_y_rate_px_s = static_cast<float>(*value);
    if (const auto value = extractJsonNumber(body, "recoil_compensation_y_px"); value.has_value()) cfg.recoil_compensation_y_px = static_cast<float>(*value);
    if (const auto value = extractJsonString(body, "left_hold_engage_button"); value.has_value()) cfg.left_hold_engage_button = parseEngageButton(*value);
    if (const auto value = extractJsonBool(body, "recoil_tune_fallback_ignore_mode_check"); value.has_value()) cfg.recoil_tune_fallback_ignore_mode_check = *value;
    if (const auto value = extractJsonNumber(body, "sendinput_gain_x"); value.has_value()) cfg.sendinput_gain_x = static_cast<float>(*value);
    if (const auto value = extractJsonNumber(body, "sendinput_gain_y"); value.has_value()) cfg.sendinput_gain_y = static_cast<float>(*value);
    if (const auto value = extractJsonNumber(body, "sendinput_max_step"); value.has_value()) cfg.sendinput_max_step = std::max(1, static_cast<int>(std::lround(*value)));
    if (const auto value = extractJsonNumber(body, "raw_max_step_x"); value.has_value()) cfg.raw_max_step_x = std::max(1, static_cast<int>(std::lround(*value)));
    if (const auto value = extractJsonNumber(body, "raw_max_step_y"); value.has_value()) cfg.raw_max_step_y = std::max(1, static_cast<int>(std::lround(*value)));
    return true;
}

std::string buildApiPayload(RuntimeConfigStore& store, SharedState& shared_state) {
    const RuntimeConfig cfg = store.snapshot();
    std::ostringstream oss;
    oss << "{"
        << "\"config\":" << buildConfigJson(cfg, store.version(), store.resetToken()) << ","
        << "\"status\":" << buildStatusJson(cfg, shared_state)
        << "}";
    return oss.str();
}

std::string httpResponse(const std::string& body, const char* content_type, const int status = 200, const char* status_text = "OK") {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << ' ' << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Cache-Control: no-store\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    return oss.str();
}

std::string readRequest(SOCKET client) {
    std::string request;
    std::array<char, 4096> buffer{};
    int content_length = 0;
    bool header_complete = false;
    while (true) {
        const int received = recv(client, buffer.data(), static_cast<int>(buffer.size()), 0);
        if (received <= 0) {
            break;
        }
        request.append(buffer.data(), static_cast<size_t>(received));
        const size_t header_end = request.find("\r\n\r\n");
        if (!header_complete && header_end != std::string::npos) {
            header_complete = true;
            const std::regex content_length_pattern(R"(Content-Length:\s*([0-9]+))", std::regex::icase);
            std::smatch match;
            if (std::regex_search(request, match, content_length_pattern) && match.size() > 1) {
                content_length = std::stoi(match[1].str());
            }
            if (request.size() >= header_end + 4 + static_cast<size_t>(content_length)) {
                break;
            }
        } else if (header_complete && request.size() >= request.find("\r\n\r\n") + 4 + static_cast<size_t>(content_length)) {
            break;
        }
    }
    return request;
}

}  // namespace

RuntimeFrontendServer::RuntimeFrontendServer(const StaticConfig& config, RuntimeConfigStore& config_store, SharedState& shared_state)
    : config_(config),
      config_store_(config_store),
      shared_state_(shared_state) {}

RuntimeFrontendServer::~RuntimeFrontendServer() {
    stop();
}

void RuntimeFrontendServer::start() {
    if (running_.exchange(true)) {
        return;
    }
    thread_ = std::thread([this]() { serve(); });
}

void RuntimeFrontendServer::stop() {
    if (!running_.exchange(false)) {
        return;
    }
#if defined(_WIN32)
    SOCKET wake = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (wake != INVALID_SOCKET) {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(config_.frontend_port);
        inet_pton(AF_INET, config_.frontend_host.c_str(), &addr.sin_addr);
        connect(wake, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        closesocket(wake);
    }
#endif
    if (thread_.joinable()) {
        thread_.join();
    }
}

void RuntimeFrontendServer::serve() {
#if defined(_WIN32)
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cout << "[frontend] WSAStartup failed.\n";
        running_ = false;
        return;
    }

    SOCKET server = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (server == INVALID_SOCKET) {
        WSACleanup();
        running_ = false;
        return;
    }

    u_long nonblocking = 1;
    ioctlsocket(server, FIONBIO, &nonblocking);
    const char one = 1;
    setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(config_.frontend_port);
    if (inet_pton(AF_INET, config_.frontend_host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (bind(server, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR || listen(server, 8) == SOCKET_ERROR) {
        std::cout << "[frontend] Failed to bind http://" << config_.frontend_host << ':' << config_.frontend_port << "/\n";
        closesocket(server);
        WSACleanup();
        running_ = false;
        return;
    }

    std::cout << "[frontend] Runtime UI: http://" << config_.frontend_host << ':' << config_.frontend_port << "/\n";
    const std::string html = buildRuntimePageHtml();

    while (running_) {
        fd_set readfds;
        FD_ZERO(&readfds);
        FD_SET(server, &readfds);
        timeval timeout{};
        timeout.tv_sec = 0;
        timeout.tv_usec = 200000;
        const int ready = select(0, &readfds, nullptr, nullptr, &timeout);
        if (ready <= 0 || !FD_ISSET(server, &readfds)) {
            continue;
        }

        SOCKET client = accept(server, nullptr, nullptr);
        if (client == INVALID_SOCKET) {
            continue;
        }
        u_long client_blocking = 0;
        ioctlsocket(client, FIONBIO, &client_blocking);

        const std::string request = readRequest(client);
        const size_t line_end = request.find("\r\n");
        const std::string request_line = line_end == std::string::npos ? request : request.substr(0, line_end);
        const size_t method_end = request_line.find(' ');
        const size_t path_end = method_end == std::string::npos ? std::string::npos : request_line.find(' ', method_end + 1);
        const std::string method = method_end == std::string::npos ? std::string{} : request_line.substr(0, method_end);
        const std::string path = path_end == std::string::npos ? std::string{} : request_line.substr(method_end + 1, path_end - method_end - 1);
        const size_t body_pos = request.find("\r\n\r\n");
        const std::string body = body_pos == std::string::npos ? std::string{} : request.substr(body_pos + 4);

        std::string response;
        if (method == "GET" && rootPathMatches(path)) {
            response = httpResponse(html, "text/html; charset=utf-8");
        } else if (method == "GET" && (pathMatches(path, "/api/pid/status") || pathMatches(path, "/api/pidf/status"))) {
            response = httpResponse(
                std::string("{\"status\":") + buildStatusJson(config_store_.snapshot(), shared_state_) + "}",
                "application/json; charset=utf-8");
        } else if (method == "GET" && pathMatches(path, "/api/recoil/profiles")) {
            response = httpResponse(buildRecoilProfilesPayload(config_), "application/json; charset=utf-8");
        } else if (method == "GET" && pathMatches(path, "/api/recoil")) {
            response = httpResponse(buildRecoilPayload(config_, config_store_, shared_state_), "application/json; charset=utf-8");
        } else if (method == "POST" && pathMatches(path, "/api/recoil")) {
            RuntimeConfig next = config_store_.snapshot();
            std::string error;
            if (applyRecoilPatch(body, next, error)) {
                config_store_.update(next);
                response = httpResponse(buildRecoilPayload(config_, config_store_, shared_state_), "application/json; charset=utf-8");
            } else {
                response = httpResponse(std::string("{\"error\":\"") + jsonEscape(error) + "\"}", "application/json; charset=utf-8", 400, "Bad Request");
            }
        } else if (method == "POST" && (pathMatches(path, "/api/pid/reset") || pathMatches(path, "/api/pidf/reset"))) {
            config_store_.requestReset();
            response = httpResponse(buildApiPayload(config_store_, shared_state_), "application/json; charset=utf-8");
        } else if (method == "POST" && pathMatches(path, "/api/input/reconnect")) {
            if (config_store_.snapshot().mouse_output_method != MouseOutputMethod::Serial) {
                response = httpResponse(
                    "{\"error\":\"Select the serial output backend before reconnecting.\"}",
                    "application/json; charset=utf-8",
                    400,
                    "Bad Request");
            } else {
                config_store_.requestInputReconnect();
                response = httpResponse(buildApiPayload(config_store_, shared_state_), "application/json; charset=utf-8");
            }
        } else if (method == "GET" && (pathMatches(path, "/api/pid") || pathMatches(path, "/api/pidf"))) {
            response = httpResponse(buildApiPayload(config_store_, shared_state_), "application/json; charset=utf-8");
        } else if (method == "POST" && (pathMatches(path, "/api/pid") || pathMatches(path, "/api/pidf"))) {
            RuntimeConfig next = config_store_.snapshot();
            std::string error;
            if (applyRuntimePatch(body, next, error)) {
                config_store_.update(next);
                response = httpResponse(buildApiPayload(config_store_, shared_state_), "application/json; charset=utf-8");
            } else {
                response = httpResponse(std::string("{\"error\":\"") + jsonEscape(error) + "\"}", "application/json; charset=utf-8", 400, "Bad Request");
            }
        } else {
            response = httpResponse("{\"error\":\"Not found.\"}", "application/json; charset=utf-8", 404, "Not Found");
        }

        send(client, response.data(), static_cast<int>(response.size()), 0);
        closesocket(client);
    }

    closesocket(server);
    WSACleanup();
#else
    running_ = false;
#endif
}

std::unique_ptr<RuntimeFrontendServer> makeRuntimeFrontend(const StaticConfig& config, RuntimeConfigStore& config_store, SharedState& shared_state) {
    return std::make_unique<RuntimeFrontendServer>(config, config_store, shared_state);
}

}  // namespace delta
