#include "ur5e_gripper_control/terminal_cancel_guard.h"
#include <joint_trajectory_controller/joint_trajectory_controller.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

#include <chrono>
#include <string>
#include <unordered_map>
#include <utility>

namespace ur5e_gripper_control {
namespace {
class TerminalCancelDiagnostics {
public:
  TerminalCancelDiagnostics(rclcpp::Logger logger, std::string goal_id)
      : logger_(logger), goal_id_(std::move(goal_id)), started_(std::chrono::steady_clock::now()) {}

  void event(const char *stage) {
    const auto now = std::chrono::steady_clock::now();
    auto &state = stages_[stage];
    ++state.calls;
    if (state.calls > 3 && now - state.last_logged < std::chrono::seconds(1)) return;
    state.last_logged = now;
    const auto elapsed = std::chrono::duration<double>(now - started_).count();
    RCLCPP_INFO(logger_, "terminal_guard: goal=%s steady_s=%.3f stage=%s sample=%u",
                goal_id_.c_str(), elapsed, stage, state.calls);
  }

  void first_callback() {
    if (!seen_first_callback_) {
      seen_first_callback_ = true;
      event("timer_first_callback");
    }
  }

private:
  struct StageState {
    unsigned int calls = 0;
    std::chrono::steady_clock::time_point last_logged{};
  };
  rclcpp::Logger logger_;
  std::string goal_id_;
  std::chrono::steady_clock::time_point started_;
  std::unordered_map<std::string, StageState> stages_;
  bool seen_first_callback_ = false;
};
}  // namespace

class TerminalSafeJointTrajectoryController
    : public joint_trajectory_controller::JointTrajectoryController {
public:
  controller_interface::CallbackReturn on_configure(
      const rclcpp_lifecycle::State &state) override {
    const auto configured = JointTrajectoryController::on_configure(state);
    if (configured != controller_interface::CallbackReturn::SUCCESS) return configured;
    const auto node = get_node();
    action_server_.reset();
    action_server_ = rclcpp_action::create_server<FollowJTrajAction>(
        node->get_node_base_interface(), node->get_node_clock_interface(),
        node->get_node_logging_interface(), node->get_node_waitables_interface(),
        std::string(node->get_name()) + "/follow_joint_trajectory",
        [this](const auto &id, const auto goal) { return goal_received_callback(id, goal); },
        [this](const auto handle) {
          const auto active = *rt_active_goal_.readFromNonRT();
          if (!active || active->gh_ != handle) {
            RCLCPP_INFO(get_node()->get_logger(),
                        "terminal_guard: reject cancel for retired or unrelated goal=%s",
                        rclcpp_action::to_string(handle->get_goal_id()).c_str());
            return rclcpp_action::CancelResponse::REJECT;
          }
          return goal_cancelled_callback(handle);
        },
        [this](const auto handle) {
          goal_accepted_callback(handle);
          const auto goal = *rt_active_goal_.readFromNonRT();
          if (!goal || goal->gh_ != handle) return;
          auto result = std::make_shared<FollowJTrajAction::Result>();
          result->error_code = FollowJTrajAction::Result::SUCCESSFUL;
          result->error_string = "Canceled after real-time goal retirement; not execution success";
          const auto goal_id = rclcpp_action::to_string(goal->gh_->get_goal_id());
          const bool replacing_timer = static_cast<bool>(goal_handle_timer_);
          goal_handle_timer_.reset();
          auto diagnostics = std::make_shared<TerminalCancelDiagnostics>(
              get_node()->get_logger(), goal_id);
          diagnostics->event(replacing_timer ? "native_timer_replaced_by_guard" : "timer_created");
          goal_handle_timer_ = get_node()->create_wall_timer(
              action_monitor_period_.to_chrono<std::chrono::nanoseconds>(),
              [this, goal, result, diagnostics] {
                diagnostics->first_callback();
                if (motion_control::flush_retired_cancel(
                        goal, [this] { return *rt_active_goal_.readFromNonRT(); }, result,
                        [diagnostics](const char *stage) { diagnostics->event(stage); }))
                  RCLCPP_INFO(get_node()->get_logger(),
                              "terminal_guard: retired cancel terminal delivered goal=%s",
                              rclcpp_action::to_string(goal->gh_->get_goal_id()).c_str());
              });
        });
    RCLCPP_INFO(node->get_logger(), "terminal_guard enabled; native JTC update and tolerances unchanged");
    return configured;
  }
};
}

PLUGINLIB_EXPORT_CLASS(ur5e_gripper_control::TerminalSafeJointTrajectoryController,
                       controller_interface::ControllerInterface)
