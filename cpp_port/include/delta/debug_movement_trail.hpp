#pragma once

#include <chrono>
#include <cmath>
#include <deque>

namespace delta {

// Output counts before the backend transform, not measured camera pixels.
// Draw relative to the newest position so the trail ends at screen center.
class DebugMovementTrail {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr auto lifetime = std::chrono::milliseconds(1500);
    static constexpr std::size_t max_points = 512;

    struct Point {
        Clock::time_point at;
        double x, y;
    };

    void clear() { points_.clear(); }

    void prune(Clock::time_point now) {
        while (!points_.empty() && now - points_.front().at >= lifetime) {
            points_.pop_front();
        }
    }

    void note(double dx, double dy, Clock::time_point now) {
        prune(now);
        if (!std::isfinite(dx) || !std::isfinite(dy) || (dx == 0 && dy == 0)) {
            return;
        }
        if (points_.empty()) {
            points_.push_back({now, 0, 0});
        }
        // Rebase on each move to avoid accumulating large absolute coordinates.
        for (auto& point : points_) {
            point.x -= dx;
            point.y -= dy;
        }
        points_.push_back({now, 0, 0});
        while (points_.size() > max_points) {
            points_.pop_front();
        }
    }

    const std::deque<Point>& points() const { return points_; }

private:
    std::deque<Point> points_;
};

}  // namespace delta
