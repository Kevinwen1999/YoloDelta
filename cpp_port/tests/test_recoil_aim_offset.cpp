#include "delta/recoil_aim_offset.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>

namespace {

void require(const bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

delta::RecoilAimOffsetContext baseContext(const delta::SteadyClock::time_point now) {
    delta::RecoilAimOffsetContext context{};
    context.enabled = true;
    context.has_target = true;
    context.recoil_mode = delta::RecoilMode::Legacy;
    context.recoil_trigger_active = true;
    context.legacy_rate_y_px_s = 20.0;
    context.now = now;
    context.max_integrate_dt_s = 0.05;
    return context;
}

}  // namespace

int main() {
    using namespace std::chrono_literals;

    const auto t0 = delta::SteadyClock::now();

    {
        delta::RecoilAimOffsetIntegrator integrator{};
        auto first = integrator.update(baseContext(t0));
        require(!first.active && first.dy == 0, "First legacy sample should prime the integrator without moving.");

        auto half = integrator.update(baseContext(t0 + 25ms));
        require(half.active && half.dy == 0 && half.offset_y == .5, "Fractional aim offset should be retained without emitting a step.");

        auto full = integrator.update(baseContext(t0 + 50ms));
        require(full.active && full.dy == 1, "Legacy carry should emit one pixel after enough time.");

        auto next_half = integrator.update(baseContext(t0 + 75ms));
        require(next_half.active && next_half.dy == 0 && next_half.offset_y == 1.5, "Legacy aim offset should accumulate across ticks.");
    }

    {
        delta::RecoilAimOffsetIntegrator integrator{};
        (void)integrator.update(baseContext(t0));
        auto moved = integrator.update(baseContext(t0 + 50ms));
        require(moved.active && moved.dy == 1, "Legacy recoil should move before reset.");

        auto inactive_context = baseContext(t0 + 75ms);
        inactive_context.recoil_trigger_active = false;
        auto inactive = integrator.update(inactive_context);
        require(!inactive.active && inactive.dy == 0, "Inactive legacy recoil should reset without moving.");

        auto restarted = integrator.update(baseContext(t0 + 100ms));
        require(!restarted.active && restarted.dy == 0, "Legacy recoil should prime again after reset.");
    }

    {
        delta::RecoilAimOffsetIntegrator integrator{};
        auto context = baseContext(t0);
        context.recoil_mode = delta::RecoilMode::AdvancedProfile;
        context.advanced_delta = {3, -7};
        const auto result = integrator.update(context);
        require(result.active, "Advanced recoil should activate when a pending delta exists.");
        require(result.consumed_advanced_delta, "Advanced recoil should report that the pending delta was consumed.");
        require(result.dx == 3 && result.dy == -7, "Advanced recoil should pass the pending delta through unchanged.");
    }

    {
        delta::RecoilAimOffsetIntegrator integrator{};
        auto context = baseContext(t0);
        context.has_target = false;
        context.advanced_delta = {5, 6};
        const auto result = integrator.update(context);
        require(!result.active, "No-target context should not produce virtual recoil.");
        require(!result.consumed_advanced_delta, "No-target context should not consume advanced recoil.");
        require(result.dx == 0 && result.dy == 0, "No-target context should return a zero offset.");
    }

    {
        delta::RecoilAimOffsetIntegrator integrator{};
        auto context = baseContext(t0);
        context.enabled = false;
        const auto result = integrator.update(context);
        require(!result.active && result.dx == 0 && result.dy == 0, "Disabled virtual recoil should return zero.");
    }

    std::cout << "delta_recoil_aim_offset_tests passed\n";
    return 0;
}
