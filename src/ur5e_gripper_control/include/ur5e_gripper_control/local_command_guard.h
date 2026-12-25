#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace motion_control {
inline bool valid_forward_period(double period) {
  return std::isfinite(period) && period >= 0. && period <= .05;
}

inline bool local_forward_due(double elapsed, double period) {
  return valid_forward_period(period) && std::isfinite(elapsed) && elapsed >= period;
}

inline bool local_stamp_valid(std::int64_t stamp, std::int64_t now_ros,
                              std::int64_t lease_ros, std::int64_t source_system,
                              std::int64_t now_system, std::int64_t lease_system) {
  // Humble Servo uses stamp=0 for immediate execution; DDS retains its publish time.
  const auto source = stamp == 0 ? source_system : stamp;
  const auto now = stamp == 0 ? now_system : now_ros;
  const auto lease = stamp == 0 ? lease_system : lease_ros;
  const double age = (now - source) * 1e-9;
  return source > 0 && lease > 0 && source >= lease && age >= -.02 && age <= .1;
}

struct LocalPoint {
  double time;
  std::vector<double> positions, velocities, accelerations, effort;
};

inline std::string reject_local_points(const std::vector<LocalPoint> &points,
                                      const std::vector<double> &current) {
  if (points.empty() || current.empty()) return "empty local trajectory or state";
  for (double q : current)
    if (!std::isfinite(q)) return "nonfinite joint state";
  double previous = 0.;
  auto origin = current;
  for (const auto &point : points) {
    if (!std::isfinite(point.time) || point.time <= previous || point.time > .2)
      return "invalid local trajectory timing";
    if (point.positions.size() != current.size() || !point.effort.empty())
      return "invalid local position or effort dimensions";
    for (const auto *optional : {&point.velocities, &point.accelerations}) {
      if (!optional->empty() && optional->size() != current.size())
        return "invalid local derivative dimensions";
      for (double value : *optional)
        if (!std::isfinite(value)) return "nonfinite local derivative";
    }
    for (size_t j = 0; j < current.size(); ++j) {
      if (!std::isfinite(point.positions[j])) return "nonfinite local position";
      // Retain the patrol's 0.25-rad/s cap, allowing 0.1 s feedback age.
      const double slack = previous == 0. ? .1 : 0.;
      if (std::fabs(point.positions[j] - origin[j]) > .25 * (point.time - previous + slack) + 1e-6)
        return "local joint displacement exceeds velocity envelope";
      if (!point.velocities.empty() && std::fabs(point.velocities[j]) > .25 + 1e-6)
        return "local joint velocity exceeds cap";
    }
    previous = point.time;
    origin = point.positions;
  }
  return {};
}
}  // namespace motion_control
