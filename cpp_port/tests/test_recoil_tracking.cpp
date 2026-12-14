#include "delta/app.hpp"
#include "delta/dispatch.hpp"
#include "delta/recoil_aim_offset.hpp"
#include "delta/recoil_output.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
class RecoilReplay final : public delta::ITrackingReplay {
public:
    std::vector<delta::ReplayResult> results;
    bool fire = true;
    bool f7 = true;
    bool switch_target = false;
    bool late_target = false;
    std::optional<delta::ReplayFrame> next(const delta::CaptureRegion&) override {
        if (index == 5) return {};
        delta::ReplayFrame frame;
        frame.now = delta::SteadyClock::time_point(std::chrono::milliseconds(1000 + index * 25));
        frame.frame.frame_ready = frame.frame.source_present = frame.now;
        frame.frame.source_id = index + 1;
        frame.frame.capture = {0, 0, 1280, 720};
        frame.toggles.left_pressed = fire && index < 4;
        frame.toggles.recoil_tune_fallback = f7;
        const int shift = switch_target && index >= 2 ? 100 : 0;
        if (!late_target || index >= 2)
            frame.detections.push_back({.bbox = {627 + shift, 347, 653 + shift, 373}, .cls = 1, .conf = .99F});
        ++index;
        return frame;
    }
    void observe(const delta::ReplayResult& result) override { results.push_back(result); }
private:
    int index = 0;
};

class RecoilHandoffReplay final : public delta::ITrackingReplay {
public:
    std::vector<delta::ReplayResult> results;
    std::optional<delta::ReplayFrame> next(const delta::CaptureRegion&) override {
        if (index == 40) return {};
        delta::ReplayFrame frame;
        frame.now = delta::SteadyClock::time_point(std::chrono::milliseconds(1000 + index * 10));
        frame.frame.frame_ready = frame.frame.source_present = frame.now;
        frame.frame.source_id = index + 1;
        frame.frame.capture = {0, 0, 1280, 720};
        frame.toggles.left_pressed = index < 38;
        frame.toggles.recoil_tune_fallback = true;
        const int x = index >= 10 ? 730 : 640;
        if (index < 19 || index >= 24)
            frame.detections.push_back({.bbox = {x - 13, 347, x + 13, 373}, .cls = 1, .conf = .99F});
        ++index;
        return frame;
    }
    void observe(const delta::ReplayResult& result) override { results.push_back(result); }
private:
    int index = 0;
};

// Feed scheduled output back into subsequent observations, while the target
// moves independently. This catches tracking undoing the recoil displacement.
class RecoilCameraReplay final : public delta::ITrackingReplay {
public:
    double max_recoil_error = 0;
    explicit RecoilCameraReplay(delta::RuntimeConfig config, bool recoil_disturbance = false)
        : runtime(config), disturbance(recoil_disturbance) {}
    std::optional<delta::ReplayFrame> next(const delta::CaptureRegion&) override {
        if (index == 160) return {};
        delta::ReplayFrame frame;
        now = delta::SteadyClock::time_point(std::chrono::milliseconds(1000 + index * 10));
        frame.now = frame.frame.frame_ready = frame.frame.source_present = now;
        frame.frame.source_id = index + 1;
        frame.frame.capture = {0, 0, 1280, 720};
        frame.toggles.left_pressed = index < 120;
        frame.toggles.recoil_tune_fallback = true;
        if (pending) {
            camera_x += pending->dx * runtime.calibrated_pixels_per_count_x;
            camera_y += pending->dy * runtime.calibrated_pixels_per_count_y;
            frame.dispatch_feedback.push_back({.command = *pending,
                .dx = pending->dx, .dy = pending->dy,
                .completed_at = now - std::chrono::milliseconds(5), .movement_sent = true,
                .recoil_dx = pending_recoil.dx, .recoil_dy = pending_recoil.dy});
        }
        if (disturbance) {
            const double recoil = runtime.recoil_mode == delta::RecoilMode::AdvancedProfile
                ? runtime.selected_recoil_profile_id == "tracking-ramp" ? std::min(40.0, index * .4) : std::min(20.0, index * 4.0)
                : std::min(index,119) * .01 * runtime.recoil_compensation_y_rate_px_s;
            camera_y -= (recoil - external_y) * runtime.calibrated_pixels_per_count_y;
            external_y = recoil;
            const double horizontal = runtime.recoil_mode == delta::RecoilMode::AdvancedProfile
                ? std::min(10.0, index * (runtime.selected_recoil_profile_id == "tracking-ramp" ? .1 : 2.0)) : 0;
            camera_x -= (horizontal - external_x) * runtime.calibrated_pixels_per_count_x;
            external_x = horizontal;
        }
        const int x = static_cast<int>(std::lround(640 + index * .5 - camera_x + (disturbance && index >= 80 ? 100 : 0)));
        const int y = static_cast<int>(std::lround(360 - camera_y));
        if (!disturbance || index < 90 || index >= 100)
            frame.detections.push_back({.bbox = {x - 13, y - 13, x + 13, y + 13}, .cls = 1, .conf = .99F});
        if (index >= 60 && index < 120) {
            if (disturbance) max_recoil_error = std::max(max_recoil_error, std::abs(camera_y));
            const double offset = disturbance ? 0.0 : runtime.recoil_mode == delta::RecoilMode::AdvancedProfile
                ? 20.0 : index * .01 * runtime.recoil_compensation_y_rate_px_s;
            // A position controller following a ramp has rate * response-time
            // lag. Allow that plus one output count and detector rounding.
            const double ramp_lag = !disturbance && runtime.recoil_mode == delta::RecoilMode::Legacy
                ? runtime.recoil_compensation_y_rate_px_s * runtime.calibrated_response_time_s
                    * runtime.calibrated_pixels_per_count_y : 0.0;
            const double tolerance = ramp_lag + runtime.calibrated_pixels_per_count_y + 1;
            if (std::abs(camera_y - offset * runtime.calibrated_pixels_per_count_y) > tolerance)
                throw std::runtime_error("Tracking must follow the recoil-shifted aim point: camera=" +
                    std::to_string(camera_y) + " expected=" +
                    std::to_string(offset * runtime.calibrated_pixels_per_count_y) +
                    " tick=" + std::to_string(index));
        }
        if (index == 159 && std::abs(camera_y) > 2)
            throw std::runtime_error("The closed camera loop must return to the target after release");
        ++index;
        return frame;
    }
    void observe(const delta::ReplayResult& result) override {
        pending = scheduler.step(now, {}, result.command, result.servo, runtime, 100,
            result.output_ready, true).command;
        pending_recoil = {};
        if (delta::calibratedControlActive(runtime)) {
            const int legacy = legacy_output.step(runtime, false, true, index <= 120, false, now,
                delta::calibratedLegacyRecoilEnabled(runtime) && result.output_ready);
            const auto output = delta::mixRecoilOutput(runtime, pending ? pending->dx : 0, pending ? pending->dy : 0,
                runtime.recoil_mode == delta::RecoilMode::AdvancedProfile ? result.recoil.scheduled_dx : 0,
                legacy + (runtime.recoil_mode == delta::RecoilMode::AdvancedProfile ? result.recoil.scheduled_dy : 0));
            if (output.dx || output.dy || output.recoil_dx || output.recoil_dy) {
                if (!pending) pending = delta::CommandPacket{.cmd_generated=now, .synthetic_recoil=true};
                pending->dx = output.dx;
                pending->dy = output.dy;
            }
            pending_recoil = {output.recoil_dx, output.recoil_dy};
        }
    }
private:
    delta::RuntimeConfig runtime;
    delta::AimCommandScheduler scheduler;
    delta::LegacyRecoilOutput legacy_output;
    delta::PendingRecoilDelta pending_recoil{};
    std::optional<delta::CommandPacket> pending;
    delta::SteadyClock::time_point now;
    int index = 0;
    double camera_x = 0, camera_y = 0;
    bool disturbance = false;
    double external_y = 0;
    double external_x = 0;
};
}

int main() try {
    delta::StaticConfig config;
    config.screen_w = 1280;
    config.screen_h = 720;
    config.recoil_profiles_dir = (std::filesystem::path(__FILE__).parent_path() / "fixtures/recoil").string();
    delta::RuntimeConfig runtime;
    runtime.detection_dampening_enable = false;
    runtime.target_guard_enable = false;
    runtime.adaptive_capture_crop_enable = false;
    runtime.calibrated_control_enable = true;
    runtime.recoil_virtual_aim_offset_enable = true;
    runtime.recoil_compensation_y_rate_px_s = 400;
    {
        auto physical = runtime;
        physical.legacy_recoil_output_enable = true;
        physical.recoil_compensation_y_rate_px_s = 40;
        RecoilCameraReplay camera(physical, true);
        delta::DeltaApp::replay(config, physical, camera);
    }
    for (int transition = 0; transition < 3; ++transition)
    for (bool calibrated : {false, true}) {
        runtime.calibrated_control_enable = calibrated;
        for (int mode = 0; mode < 3; ++mode) {
            runtime.recoil_mode = mode == 2 ? delta::RecoilMode::AdvancedProfile : delta::RecoilMode::Legacy;
            runtime.recoil_virtual_aim_offset_enable = mode == 0;
            runtime.legacy_recoil_output_enable = mode == 1;
            runtime.selected_recoil_profile_id = mode == 2 ? "tracking-test" : "";
            RecoilReplay replay;
            RecoilReplay baseline;
            replay.switch_target = baseline.switch_target = transition == 1;
            replay.late_target = baseline.late_target = transition == 2;
            baseline.fire = false;
            delta::DeltaApp::replay(config, runtime, replay);
            delta::DeltaApp::replay(config, runtime, baseline);
            const auto& held = replay.results.at(3).servo;
            const auto& base = baseline.results.at(3).servo;
            const float gain = calibrated ? runtime.calibrated_pixels_per_count_y : 1.F;
            const float expected_y = calibrated ? 0.F : (mode == 2 ? 20.F : 30.F) * gain;
            std::cout << "transition=" << transition << " calibrated=" << calibrated << " mode=" << mode
                      << " held offset=" << held.target_y - base.target_y << '\n';
            if (!held.valid || std::abs(held.target_y - base.target_y - expected_y) > .01)
                throw std::runtime_error("Tracking must retain the cumulative recoil aim point, including the final profile step");
            if (calibrated && std::abs(held.velocity_y - base.velocity_y -
                    0.F) > .01)
                throw std::runtime_error("Recoil must not become a calibrated tracking correction");
            if (mode == 2 && std::abs(held.target_x - base.target_x -
                    (calibrated ? 0.F : 10.F)) > .01)
                throw std::runtime_error("Profile horizontal recoil must shift the tracking aim point");
            if (std::abs(replay.results.at(4).servo.target_y - baseline.results.at(4).servo.target_y) > .01)
                throw std::runtime_error("Releasing fire must clear the recoil aim offset");
        }
    }
    // Standalone ownership must survive disabled engagement and unready targets.
    runtime.recoil_mode = delta::RecoilMode::Legacy;
    runtime.legacy_recoil_output_enable = true;
    runtime.calibrated_control_enable = false;
    if (delta::recoilTrackingOwnsOutput(runtime, true, false) ||
        delta::recoilTrackingOwnsOutput(runtime, false, true) ||
        !delta::recoilTrackingOwnsOutput(runtime, true, true))
        throw std::runtime_error("Only engaged tracking with a ready target may suppress standalone recoil");
    delta::RecoilAimOffsetIntegrator integrator;
    delta::RecoilAimOffsetContext context;
    context.enabled = context.has_target = context.recoil_trigger_active = true;
    context.recoil_mode = delta::RecoilMode::AdvancedProfile;
    context.advanced_delta = {5, 10};
    integrator.update(context);
    context.advanced_delta = {};
    if (integrator.update(context).offset_y != 10)
        throw std::runtime_error("A zero scheduler delta must hold the previous aim offset");
    ++context.sequence_id;
    if (integrator.update(context).offset_y != 0)
        throw std::runtime_error("A new profile sequence must discard the previous offset");
    context.advanced_delta = {3, -4};
    integrator.update(context);
    context.has_target = false;
    if (integrator.update(context).active)
        throw std::runtime_error("Losing the tracking target must reset its recoil offset");
    context.has_target = true;
    context.advanced_delta = {};
    if (integrator.update(context).offset_y != 0)
        throw std::runtime_error("Reacquisition must not replay an old tracking offset");
    for (auto mode : {delta::RecoilMode::Legacy, delta::RecoilMode::AdvancedProfile}) {
        runtime.calibrated_control_enable = true;
        runtime.recoil_mode = mode;
        runtime.selected_recoil_profile_id = "tracking-test";
        runtime.recoil_compensation_y_rate_px_s = 40;
        for (float gain : {.4F, 1.F, 2.F}) {
          for (float response : {.02F, .08F, .2F}) {
            runtime.calibrated_pixels_per_count_x = runtime.calibrated_pixels_per_count_y = gain;
            auto physical = runtime;
            physical.calibrated_response_time_s = response;
            physical.selected_recoil_profile_id = "tracking-ramp";
            RecoilCameraReplay camera(physical, true);
            delta::DeltaApp::replay(config, physical, camera);
            std::cout << "cancellation mode=" << int(mode) << " gain=" << gain << " response=" << response
                      << " max_error_px=" << camera.max_recoil_error << '\n';
          }
        }
        auto handoff_runtime = runtime;
        handoff_runtime.detection_dampening_enable = true;
        handoff_runtime.detection_dampening_stable_frames = 3;
        handoff_runtime.target_max_lost_frames = 1;
        RecoilHandoffReplay handoff;
        delta::DeltaApp::replay(config, handoff_runtime, handoff);
        int ready_before = 0, ready_after_switch = 0, ready_after_loss = 0;
        for (int i = 0; i < 40; ++i) {
            const auto& result = handoff.results.at(i);
            const double expected = i >= 38 ? 0 : mode == delta::RecoilMode::Legacy ? i * .4 : std::min(20.0, i * 4.0);
            if (std::abs(result.recoil.aim_offset_y - expected) > .001)
                throw std::runtime_error("Firing progress must survive dampening, target switching, and loss");
            if (!result.output_ready) continue;
            if (std::abs(result.recoil_tracking_offset.second) > .001)
                throw std::runtime_error("Calibrated tracking must not multiply the firing offset");
            if (i < 10) ++ready_before;
            else if (i < 19) ++ready_after_switch;
            else if (i >= 24 && i < 38) ++ready_after_loss;
        }
        if (!ready_before || !ready_after_switch || !ready_after_loss)
            throw std::runtime_error("The handoff fixture must exercise ready output before and after each transition");
    }
    std::cout << "delta_recoil_tracking_tests passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
