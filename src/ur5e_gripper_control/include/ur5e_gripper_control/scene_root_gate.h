#pragma once

#include <cmath>

namespace motion_control::scene_coordinates {

struct RootCheckSample {
  double age_s;
  double translation_delta_m;
  double rotation_delta;
};

inline bool root_sample_verified(const RootCheckSample &sample) {
  return std::isfinite(sample.age_s) &&
         std::isfinite(sample.translation_delta_m) &&
         std::isfinite(sample.rotation_delta) &&
         sample.age_s >= -.01 && sample.age_s <= .1 &&
         sample.translation_delta_m >= 0. && sample.translation_delta_m <= 1e-4 &&
         sample.rotation_delta >= 0. && sample.rotation_delta <= 1e-4;
}

// Observe a new valid pair before authorizing motion. Never reuse an old clear
// result, accept a sample after the deadline, or change the geometry/age limits.
template <class Sample, class Now, class Pause>
bool wait_root_verified(Sample sample, Now now, Pause pause, double timeout_s) {
  const double start = now();
  if (!std::isfinite(start) || !std::isfinite(timeout_s) || timeout_s <= 0.) return false;
  double previous = start;
  for (;;) {
    const double before = now();
    if (!std::isfinite(before) || before < previous || before-start >= timeout_s) return false;
    const auto observed = sample();
    const double after = now();
    if (!std::isfinite(after) || after < before || after-start >= timeout_s) return false;
    if (root_sample_verified(observed)) return true;
    previous = after;
    pause();
  }
}

}  // namespace motion_control::scene_coordinates
