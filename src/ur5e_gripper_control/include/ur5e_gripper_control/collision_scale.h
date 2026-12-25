#pragma once

#include <algorithm>
#include <cmath>

namespace motion_control {
inline double proximity_scale(bool collision, double distance, double threshold) {
  if (collision || !std::isfinite(distance) || distance < 0. ||
      !std::isfinite(threshold) || threshold <= 0.) return 0.;
  if (distance >= threshold) return 1.;
  return std::exp(-std::log(.001) / threshold * (distance-threshold));
}

inline double collision_scale(bool self_collision, double self_distance, double self_threshold,
                              bool world_collision, double world_distance, double world_threshold) {
  return std::min(proximity_scale(self_collision, self_distance, self_threshold),
                  proximity_scale(world_collision, world_distance, world_threshold));
}
}
