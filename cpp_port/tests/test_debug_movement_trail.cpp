#include "delta/debug_movement_trail.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
}

int main() {
    try {
        using Trail = delta::DebugMovementTrail;
        using namespace std::chrono_literals;
        Trail trail;
        const auto start = Trail::Clock::time_point(10s);
        trail.note(10, 0, start);
        trail.note(0, 5, start + 100ms);
        const auto& points = trail.points();
        require(points.size() == 3, "Every delivered turn must be retained");
        require(points[0].x == -10 && points[0].y == -5 &&
                points[1].x == 0 && points[1].y == -5 &&
                points[2].x == 0 && points[2].y == 0,
                "The output curve must end at center with the correct directions");
        trail.note(0, 0, start + 200ms);
        trail.note(std::numeric_limits<double>::infinity(), 1, start + 200ms);
        require(points.size() == 3, "Idle and invalid movement must not add samples");
        trail.prune(start + 1500ms);
        require(points.size() == 1, "Expired segments must disappear even without new movement");
        trail.note(-4, 2, start + 3s);
        require(points.size() == 2 && points.front().x == 4 && points.front().y == -2,
                "Movement after an idle gap must start a fresh trail");
        trail.clear();
        require(points.empty(), "Disabling must clear trail history");
        for (int i = 0; i < 2000; ++i) trail.note(1, 1, start);
        require(points.size() == Trail::max_points, "High-rate output must use bounded memory");
        std::cout << "Movement trail checks passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
