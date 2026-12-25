#pragma once

#include "ur5e_gripper_control/bounded_collision_query.h"
#include <moveit_servo/servo_parameters.h>
#include <moveit/planning_scene_monitor/planning_scene_monitor.h>
#include <std_msgs/msg/float64.hpp>
#include <atomic>

namespace motion_control {
class BoundedCollisionCheck {
public:
  BoundedCollisionCheck(const rclcpp::Node::SharedPtr &node,
      const moveit_servo::ServoParameters::SharedConstPtr &parameters,
      const planning_scene_monitor::PlanningSceneMonitorPtr &scene)
      : node_(node), parameters_(parameters), scene_(scene) {
    publisher_ = node_->create_publisher<std_msgs::msg::Float64>(
        "~/collision_velocity_scale", rclcpp::SystemDefaultsQoS());
  }
  void start() {
    if (!timer_) timer_ = node_->create_wall_timer(
        std::chrono::duration<double>(1./parameters_->collision_check_rate), [this] { run(); });
  }
  void setPaused(bool paused) { paused_.store(paused); }
private:
  void run() {
    if (paused_.load()) return;
    std_msgs::msg::Float64 message;
    try {
      const auto begin = std::chrono::steady_clock::now();
      auto state = scene_->getStateMonitor()->getCurrentState();
      state->updateCollisionBodyTransforms();
      auto locked_scene = planning_scene_monitor::LockedPlanningSceneRO(scene_);
      const auto sample = collision_sample(*locked_scene.operator->(), *state, parameters_->move_group_name,
          parameters_->self_collision_proximity_threshold,
          parameters_->scene_collision_proximity_threshold, true);
      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
      // A slow query must not publish an old clear result as fresh clearance.
      message.data = elapsed <= 2./parameters_->collision_check_rate ? sample.scale : 0.;
      RCLCPP_INFO_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
          "BOUNDED_COLLISION wall_s=%.6f scale=%.6f self=%s world=%s",
          elapsed, message.data, sample.self_collision ? "true" : "false",
          sample.world_collision ? "true" : "false");
    } catch (const std::exception &error) {
      message.data = 0.;
      RCLCPP_ERROR_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
          "bounded collision query failed closed: %s", error.what());
    }
    if (!paused_.load()) publisher_->publish(message);
  }
  rclcpp::Node::SharedPtr node_;
  moveit_servo::ServoParameters::SharedConstPtr parameters_;
  planning_scene_monitor::PlanningSceneMonitorPtr scene_;
  std::atomic_bool paused_{true};
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr publisher_;
  rclcpp::TimerBase::SharedPtr timer_;
};
}
