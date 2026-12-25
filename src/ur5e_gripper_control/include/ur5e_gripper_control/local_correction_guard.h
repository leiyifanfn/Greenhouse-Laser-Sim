#pragma once

#include <cmath>
#include <algorithm>
#include <set>
#include <string>
#include <vector>

namespace local_correction {
inline std::string reject_state(const std::vector<std::string> &names,
                                const std::vector<double> &positions,
                                const std::vector<std::string> &required,
                                double age_s) {
  if (!std::isfinite(age_s) || std::fabs(age_s) > .1)
    return "stale local joint state";
  if (names.empty() || names.size() != positions.size() ||
      std::set<std::string>(names.begin(), names.end()).size() != names.size())
    return "invalid local joint state dimensions";
  for (double position : positions)
    if (!std::isfinite(position)) return "nonfinite local joint state";
  for (const auto &name : required)
    if (std::find(names.begin(), names.end(), name) == names.end())
      return "missing arm joint state";
  return {};
}

inline std::string reject_path(double fraction,
                               const std::vector<std::vector<double>> &positions,
                               const std::vector<double> &times) {
  if (!std::isfinite(fraction) || fraction < 1.0 - 1e-6)
    return "incomplete local path";
  if (positions.size() < 2 || positions.size() != times.size() ||
      positions.front().empty())
    return "empty local trajectory";
  for (size_t i = 0; i < positions.size(); ++i) {
    if (!std::isfinite(times[i]) || times[i] < 0.0 ||
        (i > 0 && times[i] <= times[i - 1]))
      return "invalid trajectory timing";
    if (positions[i].size() != positions.front().size())
      return "invalid joint dimensions";
    for (size_t j = 0; j < positions[i].size(); ++j) {
      if (!std::isfinite(positions[i][j])) return "nonfinite joint value";
      if (i > 0 && std::fabs(positions[i][j] - positions[i - 1][j]) > .25)
        return "local joint jump";
    }
  }
  if (times.back() <= 0.0 || times.back() > 2.0)
    return "local trajectory exceeds 2-second budget";
  return {};
}
} // namespace local_correction
