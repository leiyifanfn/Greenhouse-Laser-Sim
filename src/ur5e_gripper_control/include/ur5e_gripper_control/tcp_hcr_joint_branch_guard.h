#pragma once

#include "ur5e_gripper_control/local_correction_guard.h"
#include <cmath>
#include <string>
#include <vector>

namespace tcp_hcr_joint_branch {

inline std::string ordered_current_seed(const std::vector<std::string> &names,
                                        const std::vector<double> &positions,
                                        const std::vector<std::string> &required,
                                        double age_s, std::vector<double> &seed) {
  seed.clear();
  const auto reason = local_correction::reject_state(names, positions, required, age_s);
  if (!reason.empty()) return reason;
  for (const auto &name : required) {
    const auto i = std::find(names.begin(), names.end(), name) - names.begin();
    seed.push_back(positions[i]);
  }
  return {};
}

// Select an equivalent IK target only; measured state is never normalized.
// Caller must restrict this to a one-variable revolute joint, verify FK and
// pass the resulting target through the usual collision-checked planner.
inline bool nearest_bounded_equivalent(double current, double raw, double lower,
                                       double upper, double &selected) {
  if (!std::isfinite(current) || !std::isfinite(raw) ||
      !std::isfinite(lower) || !std::isfinite(upper) || lower > upper)
    return false;
  const double period = 2. * std::acos(-1.);
  const double first = std::ceil((lower - raw) / period);
  const double last = std::floor((upper - raw) / period);
  if (!std::isfinite(first) || !std::isfinite(last) || first > last) return false;
  const double turns = std::max(first, std::min(last, std::round((current - raw) / period)));
  selected = raw + turns * period;
  return std::isfinite(selected) && selected >= lower && selected <= upper;
}

// This validates one IK result seeded from the current state.  It does not
// claim that the result is globally nearest: that would require enumerating
// all collision-free IK solutions, which MoveGroupInterface does not expose.
inline std::string reject_seeded_endpoint(const std::vector<double> &current,
                                          const std::vector<double> &candidate,
                                          double max_joint_delta_rad) {
  if (!std::isfinite(max_joint_delta_rad) || max_joint_delta_rad <= 0.)
    return "invalid TCP-HCR endpoint joint-delta bound";
  if (current.empty() || current.size() != candidate.size())
    return "TCP-HCR IK endpoint dimension mismatch";
  for (size_t i = 0; i < current.size(); ++i) {
    if (!std::isfinite(current[i]) || !std::isfinite(candidate[i]))
      return "nonfinite TCP-HCR IK endpoint";
    // Intentionally compare raw controller/model coordinates.  Do not wrap a
    // measured or planned state across +/- 2pi: that would disguise the exact
    // discontinuity this guard is intended to reject.
    if (std::fabs(candidate[i] - current[i]) > max_joint_delta_rad)
      return "TCP-HCR IK endpoint exceeds current-branch joint-delta bound";
  }
  return {};
}

}  // namespace tcp_hcr_joint_branch
