#pragma once
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit_msgs/action/execute_trajectory.hpp>
#include <moveit_msgs/msg/collision_object.hpp>
#include <moveit_msgs/srv/get_planning_scene.hpp>
#include <moveit_msgs/srv/get_position_ik.hpp>
#include <moveit_msgs/srv/apply_planning_scene.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "ur5e_gripper_control/srv/fire.hpp"
#include "ur5e_gripper_control/srv/plan_cartesian_path.hpp"
#include "ur5e_gripper_control/srv/plan_to_pose.hpp"
#include "ur5e_gripper_control/srv/start_joint_trajectory.hpp"
#include "ur5e_gripper_control/srv/sync_collision_world.hpp"
#include "ur5e_gripper_control/motion_ownership.h"

class UR5eGripper : public rclcpp::Node {
public:
  explicit UR5eGripper(const rclcpp::NodeOptions &options);
  void init();
  // Call only after executor workers have joined. Break the node/MoveGroup cycle.
  void shutdown_runtime();

  // void get_target_pose_list(std::vector<std::vector<double>> &target_pose_list);
  void get_joint_target_positions(
      moveit::planning_interface::MoveGroupInterfacePtr move_group,
      const std::vector<double> &target_pose, const std::string &reference_frame,
      std::vector<double> &joint_target_positions);
  bool plan_and_execute(const std::vector<double> &target_pose);
  bool plan_and_execute_joints(const std::vector<double> &joint_values);
  bool plan_to_pose(const std::vector<double> &target_pose,
                    moveit::planning_interface::MoveGroupInterface::Plan &out_plan,
                    const std::string &planner = "",
                    double plan_timeout_sec = 0.0);
  bool execute_plan(const moveit::planning_interface::MoveGroupInterface::Plan &plan);
  void set_end_effector_link(const std::string &link_name);
  void get_cube_pose(const std::string &from_frame, const std::string &to_frame,
                    std::vector<double> &cube_pose);
  moveit::core::MoveItErrorCode go_to_ready_position();

private:
  void str_list_2_double_list(const std::vector<std::string> &str_list,
                              std::vector<std::vector<double>> &double_list);

  // Service callbacks: expose motion capabilities to remote (Python) nodes.
  void plan_to_pose_cb(
      const ur5e_gripper_control::srv::PlanToPose::Request::SharedPtr request,
      ur5e_gripper_control::srv::PlanToPose::Response::SharedPtr response);
  void plan_local_correction_cb(
      const ur5e_gripper_control::srv::PlanToPose::Request::SharedPtr request,
      ur5e_gripper_control::srv::PlanToPose::Response::SharedPtr response);
  void plan_cartesian_path_cb(
      const ur5e_gripper_control::srv::PlanCartesianPath::Request::SharedPtr request,
      ur5e_gripper_control::srv::PlanCartesianPath::Response::SharedPtr response);
  void execute_plan_cb(
      const std_srvs::srv::Trigger::Request::SharedPtr request,
      std_srvs::srv::Trigger::Response::SharedPtr response);
  void abort_execution_cb(
      const std_srvs::srv::Trigger::Request::SharedPtr request,
      std_srvs::srv::Trigger::Response::SharedPtr response);
  void go_ready_cb(
      const std_srvs::srv::Trigger::Request::SharedPtr request,
      std_srvs::srv::Trigger::Response::SharedPtr response);
  void fire_cb(
      const ur5e_gripper_control::srv::Fire::Request::SharedPtr request,
      ur5e_gripper_control::srv::Fire::Response::SharedPtr response);
  void plan_ready_return_cb(const std_srvs::srv::Trigger::Request::SharedPtr,
                            std_srvs::srv::Trigger::Response::SharedPtr);
  moveit_msgs::msg::PlanningScene read_ready_scene();
  moveit::core::RobotStatePtr ready_observed_state();
  bool ready_plan_still_current(std::string &reason);
  bool ready_return_enabled_=false, ready_return_plan_=false;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr ready_plan_srv_;
  moveit_msgs::msg::PlanningScene ready_scene_snapshot_;
  std::uint64_t ready_scene_generation_=0;
  std::vector<double> ready_start_q_;
  Eigen::Isometry3d ready_start_root_=Eigen::Isometry3d::Identity();
  std::chrono::steady_clock::time_point ready_planned_at_;
  bool state_stopped();
  void initialize_scene_sync();
  bool update_floating_root(moveit::core::RobotState &state);
  void sync_collision_world_cb(
      const ur5e_gripper_control::srv::SyncCollisionWorld::Request::SharedPtr request,
      ur5e_gripper_control::srv::SyncCollisionWorld::Response::SharedPtr response);
  bool state_fresh();
  std::string tcp_hcr_seeded_ik(const geometry_msgs::msg::PoseStamped &pose,
                                const std::vector<double> &current,
                                std::vector<double> &endpoint);
  std::uint64_t start_owned(const moveit_msgs::msg::RobotTrajectory &trajectory);
  void stop_owned(std::uint64_t expected_generation,
                  motion_control::StopOrigin origin);
  void hold_local(std::uint64_t generation);
  void local_command(const trajectory_msgs::msg::JointTrajectory::SharedPtr message,
                     const rclcpp::MessageInfo &info);

  std::shared_ptr<moveit::planning_interface::MoveGroupInterface> move_group_;
  // Keep original construction order. In passive diagnostics only, discard
  // this bootstrap client after the last obstacle is loaded.
  std::unique_ptr<moveit::planning_interface::PlanningSceneInterface> planning_scene_interface_ =
      std::make_unique<moveit::planning_interface::PlanningSceneInterface>();
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  moveit::planning_interface::MoveGroupInterface::Plan last_plan_;
  bool has_last_plan_ = false;

  rclcpp::Service<ur5e_gripper_control::srv::PlanToPose>::SharedPtr plan_to_pose_srv_;
  rclcpp::Service<ur5e_gripper_control::srv::PlanToPose>::SharedPtr local_correction_srv_;
  rclcpp::Service<ur5e_gripper_control::srv::PlanCartesianPath>::SharedPtr plan_cartesian_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr execute_plan_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr abort_execution_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr go_ready_srv_;
  rclcpp::Service<ur5e_gripper_control::srv::Fire>::SharedPtr fire_srv_;
  rclcpp::Service<moveit_msgs::srv::GetPlanningScene>::SharedPtr canonical_world_srv_;
  std::vector<moveit_msgs::msg::CollisionObject> canonical_world_;
  rclcpp::Service<ur5e_gripper_control::srv::SyncCollisionWorld>::SharedPtr scene_sync_srv_;
  rclcpp::Client<moveit_msgs::srv::GetPlanningScene>::SharedPtr scene_read_cli_;
  rclcpp::Client<moveit_msgs::srv::ApplyPlanningScene>::SharedPtr scene_apply_cli_;
  rclcpp::Client<moveit_msgs::srv::GetPositionIK>::SharedPtr ik_client_;
  rclcpp::CallbackGroup::SharedPtr ik_rpc_group_;
  rclcpp::CallbackGroup::SharedPtr scene_rpc_group_;
  std::atomic<bool> scene_sync_safe_{true};
  bool scene_sync_faulted_ = false;
  bool world_frame_planning_ = false;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr scene_invalidate_srv_;
  std::uint64_t scene_sync_generation_ = 0;
  std::vector<moveit_msgs::msg::CollisionObject> scene_sync_expected_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr laser_fire_pub_;
  rclcpp::Service<ur5e_gripper_control::srv::StartJointTrajectory>::SharedPtr start_joint_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr acquire_local_srv_, release_local_srv_, idle_srv_, stopped_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr local_active_srv_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr joint_command_pub_;
  rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr local_command_sub_;
  rclcpp::TimerBase::SharedPtr local_watchdog_;
  rclcpp::CallbackGroup::SharedPtr action_cb_group_;
  rclcpp::CallbackGroup::SharedPtr motion_status_cb_group_;
  std::mutex motion_mutex_;
  std::condition_variable motion_changed_;
  motion_control::Ownership ownership_;
  rclcpp_action::ClientGoalHandle<moveit_msgs::action::ExecuteTrajectory>::SharedPtr execution_goal_;
  std::uint64_t result_generation_ = 0;
  bool execution_success_ = false;
  bool local_servo_enabled_ = false;
  std::int64_t local_start_ns_ = 0;
  std::int64_t local_start_system_ns_ = 0;
  std::chrono::steady_clock::time_point local_last_command_;
  std::chrono::steady_clock::time_point local_last_forwarded_;
  double local_command_min_interval_s_ = 0.;
  int stopped_samples_ = 0;
  std::int64_t previous_state_stamp_ = -1;
  double maximum_state_speed_ = 0.;
  double stopped_velocity_tolerance_ = .2;
  bool simulation_position_stop_ = false;
  motion_control::PositionWindow stopped_position_window_;

  std::atomic<bool> executing_{false};
  std::atomic<bool> execution_cancel_pending_{false};
  rclcpp_action::Client<moveit_msgs::action::ExecuteTrajectory>::SharedPtr
      execution_cancel_client_;
  // abort_execution 专用回调组：MultiThreadedExecutor 只在跨回调组之间并发，
  // 同一 MutuallyExclusive 组内回调串行。若 abort 服务与阻塞中的 execute_plan
  // 共享默认组，abort 请求会在 DDS 里积压到 execute 返回后才被处理（届时空转
  // 静默 no-op）；独立成组才能让 abort 在执行中途真正打断 execute。
  rclcpp::CallbackGroup::SharedPtr abort_cb_group_;
  rclcpp::CallbackGroup::SharedPtr local_state_cb_group_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr local_state_sub_;
  std::mutex local_state_mutex_;
  sensor_msgs::msg::JointState::SharedPtr local_joint_state_;
  // init() 里 setPlanningTime 的值；单次覆盖在计划后复位。
  double default_planning_time_ = 10.0;
  // Default-off TCP-HCR experiment candidate.  It is considered only for an
  // explicit global RRTConnect request; the local correction route remains
  // Cartesian and retains its existing bounds/guards.
  bool tcp_hcr_closest_current_ik_enabled_ = false;
  bool tcp_hcr_equivalent_ik_enabled_ = false;
  double tcp_hcr_closest_current_ik_max_joint_delta_rad_ = 3.14159265358979323846;

  // std::vector<std::vector<double>> target_pose_list_;
  const std::string PLANNING_GROUP = "ur_manipulator";
};
