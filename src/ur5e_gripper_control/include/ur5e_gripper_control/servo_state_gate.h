#pragma once

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

namespace motion_control {

// A Servo run is permitted only when every active joint in its MoveIt group is known.
inline bool known_required_joints(const std::vector<std::string>& required,
                                  const std::vector<std::string>& missing)
{
  return !required.empty() && std::all_of(required.begin(), required.end(), [&missing](const auto& joint) {
           return std::find(missing.begin(), missing.end(), joint) == missing.end();
         });
}

inline bool operation_requires_complete_group(const std::string_view operation)
{
  return operation == "start_servo" || operation == "unpause_servo";
}

}  // namespace motion_control
