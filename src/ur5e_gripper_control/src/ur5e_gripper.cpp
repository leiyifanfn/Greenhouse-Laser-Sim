#include "ur5e_gripper_control/ur5e_gripper.h"
#include "ur5e_gripper_control/local_correction_guard.h"
#include "ur5e_gripper_control/local_command_guard.h"
#include "ur5e_gripper_control/static_world_collisions.h"
#include "ur5e_gripper_control/tcp_hcr_joint_branch_guard.h"
#include <algorithm>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <future>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <iomanip>
#include <limits>
#include <moveit_msgs/msg/collision_object.hpp>
#include <moveit/robot_trajectory/robot_trajectory.h>
#include <moveit/robot_state/conversions.h>
#include <moveit/trajectory_processing/iterative_time_parameterization.h>
#include <moveit_msgs/msg/move_it_error_codes.hpp>
#include <shape_msgs/msg/mesh.hpp>
#include <shape_msgs/msg/mesh_triangle.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <sstream>
#include <stdexcept>
#include <set>
#include <string>
#include <vector>

namespace {
bool load_obj_mesh(const std::string &path, double scale,
                   shape_msgs::msg::Mesh &mesh) {
  std::ifstream f(path);
  if (!f.is_open()) {
    return false;
  }
  std::vector<geometry_msgs::msg::Point> verts;
  std::string ln;
  while (std::getline(f, ln)) {
    if (ln.rfind("v ", 0) == 0) {
      std::istringstream vss(ln.substr(2));
      double x, y, z;
      if (vss >> x >> y >> z) {
        geometry_msgs::msg::Point p;
        p.x = x * scale;
        p.y = y * scale;
        p.z = z * scale;
        verts.push_back(p);
      }
    } else if (ln.rfind("f ", 0) == 0) {
      std::vector<int> idx;
      std::istringstream ss(ln.substr(2));
      std::string tok;
      while (ss >> tok) {
        size_t slash = tok.find('/');
        if (slash != std::string::npos) {
          tok = tok.substr(0, slash);
        }
        int i = std::atoi(tok.c_str()) - 1;  // OBJ 1-based
        if (i >= 0 && i < static_cast<int>(verts.size())) {
          idx.push_back(i);
        }
      }
      for (size_t k = 1; k + 1 < idx.size(); ++k) {
        shape_msgs::msg::MeshTriangle tri;
        tri.vertex_indices[0] = static_cast<uint32_t>(idx[0]);
        tri.vertex_indices[1] = static_cast<uint32_t>(idx[k]);
        tri.vertex_indices[2] = static_cast<uint32_t>(idx[k + 1]);
        mesh.triangles.push_back(tri);
      }
    }
  }
  mesh.vertices = verts;
  return !verts.empty() && !mesh.triangles.empty();
}

geometry_msgs::msg::Quaternion yaw_quat(double yaw) {
  geometry_msgs::msg::Quaternion q;
  q.z = std::sin(yaw * 0.5);
  q.w = std::cos(yaw * 0.5);
  return q;
}

void log_plan_joint_metrics(
    const rclcpp::Logger &logger, const char *kind,
    const trajectory_msgs::msg::JointTrajectory &trajectory,
    const moveit::core::RobotModel &model, double trajectory_s) {
  const char *enabled = std::getenv("VISUAL_SERVOING_TRAJECTORY_METRICS");
  if (!enabled || std::string(enabled) != "1" || trajectory.points.empty() ||
      !std::isfinite(trajectory_s)) return;
  const auto &names = trajectory.joint_names;
  const auto &model_names = model.getVariableNames();
  if (std::any_of(names.begin(), names.end(), [&](const auto &name) {
        return std::find(model_names.begin(), model_names.end(), name) == model_names.end();
      })) return;
  for (const auto &point : trajectory.points) {
    if (point.positions.size() != names.size() ||
        !std::all_of(point.positions.begin(), point.positions.end(),
                     [](double value) { return std::isfinite(value); })) return;
  }
  std::ostringstream log;
  log << std::setprecision(17) << "{\"kind\":\"" << kind
      << "\",\"trajectory_sim_s\":" << trajectory_s << ",\"joints\":{";
  for (size_t i = 0; i < names.size(); ++i) {
    const auto &bounds = model.getVariableBounds(names[i]);
    double travel = 0.;
    double reserve = std::numeric_limits<double>::infinity();
    double previous = trajectory.points.front().positions[i];
    for (const auto &point : trajectory.points) {
      const double q = point.positions[i];
      travel += std::abs(q - previous);
      previous = q;
      if (bounds.position_bounded_) {
        reserve = std::min(reserve, std::min(q - bounds.min_position_,
                                            bounds.max_position_ - q));
      }
    }
    if (i != 0) log << ',';
    log << '\"' << names[i] << "\":{\"start_rad\":"
        << trajectory.points.front().positions[i] << ",\"end_rad\":" << previous
        << ",\"travel_rad\":" << travel << ",\"minimum_sampled_reserve_rad\":";
    if (std::isfinite(reserve)) log << reserve;
    else log << "null";
    log << '}';
  }
  log << "}}";
  RCLCPP_INFO(logger, "PLAN_JOINT_METRICS %s", log.str().c_str());
}

}  // namespace

UR5eGripper::UR5eGripper(const rclcpp::NodeOptions &options)
    : Node("ur5e_gripper", options) {
  /* get the target pose list from parameter server */

  tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
  RCLCPP_INFO(this->get_logger(), "Create Tf buffer and listener");
}

void UR5eGripper::shutdown_runtime() {
  local_watchdog_.reset();
  local_command_sub_.reset();
  local_state_sub_.reset();
  execution_goal_.reset();
  execution_cancel_client_.reset();
  move_group_.reset();
  tf_listener_.reset();
  tf_buffer_.reset();
}

void UR5eGripper::init() {
  /* create move group interface */
  move_group_ = std::make_shared<moveit::planning_interface::MoveGroupInterface>(
      shared_from_this(), PLANNING_GROUP);
  move_group_->setMaxVelocityScalingFactor(0.30);
  move_group_->setMaxAccelerationScalingFactor(0.30);
  move_group_->setPlanningTime(10.0);
  default_planning_time_ = 10.0;  // T-8：plan_timeout_sec 单次覆盖后复位基准
  if (!this->has_parameter("tcp_hcr_closest_current_ik_enabled"))
    this->declare_parameter<bool>("tcp_hcr_closest_current_ik_enabled", false);
  if (!this->has_parameter("tcp_hcr_closest_current_ik_max_joint_delta_rad"))
    this->declare_parameter<double>("tcp_hcr_closest_current_ik_max_joint_delta_rad", M_PI);
  if (!this->has_parameter("tcp_hcr_equivalent_ik_enabled"))
    this->declare_parameter<bool>("tcp_hcr_equivalent_ik_enabled", false);
  tcp_hcr_equivalent_ik_enabled_ = this->get_parameter("tcp_hcr_equivalent_ik_enabled").as_bool();
  tcp_hcr_closest_current_ik_enabled_ =
      this->get_parameter("tcp_hcr_closest_current_ik_enabled").as_bool();
  tcp_hcr_closest_current_ik_max_joint_delta_rad_ = this->get_parameter(
      "tcp_hcr_closest_current_ik_max_joint_delta_rad").as_double();
  if (!std::isfinite(tcp_hcr_closest_current_ik_max_joint_delta_rad_) ||
      tcp_hcr_closest_current_ik_max_joint_delta_rad_ <= 0. ||
      tcp_hcr_closest_current_ik_max_joint_delta_rad_ > M_PI)
    throw std::runtime_error("TCP-HCR endpoint joint-delta bound must be in (0, pi]");
  if (tcp_hcr_equivalent_ik_enabled_ && !tcp_hcr_closest_current_ik_enabled_)
    throw std::runtime_error("equivalent IK candidate requires seeded IK");
  if (tcp_hcr_closest_current_ik_enabled_ &&
      !this->get_parameter("use_sim_time").as_bool())
    throw std::runtime_error("TCP-HCR closest-current IK candidate is simulation-only");
  ik_rpc_group_ = this->create_callback_group(rclcpp::CallbackGroupType::Reentrant);
  ik_client_ = this->create_client<moveit_msgs::srv::GetPositionIK>(
      "/compute_ik", rmw_qos_profile_services_default, ik_rpc_group_);

  motion_control::apply_static_world(*this, *planning_scene_interface_, &canonical_world_);

  {
    moveit_msgs::msg::CollisionObject ground;
    ground.id = "soil_ground";
    ground.header.frame_id = "world";
    ground.operation = moveit_msgs::msg::CollisionObject::ADD;
    shape_msgs::msg::SolidPrimitive prim;
    prim.type = prim.BOX;
    prim.dimensions = {4.0, 4.0, 0.05};
    ground.primitives.push_back(prim);
    geometry_msgs::msg::Pose pose;
    pose.position.x = 0.0;
    pose.position.y = 0.0;
    pose.position.z = -0.025;
    pose.orientation.w = 1.0;
    ground.primitive_poses.push_back(pose);
    if (planning_scene_interface_->applyCollisionObject(ground)) {
      canonical_world_.push_back(ground);
    }
    RCLCPP_INFO(this->get_logger(),
                "added soil_ground collision box to planning scene "
                "(world center: (0.00, 0.00, -0.025), size: 4.0 x 4.0 x 0.05)");
  }

  /* Lever B（T-8 碰撞修复）：把 plant14 的真实叶 mesh 加进规划场景。
   * soil_ground 之外 MoveIt 对植株一无所知——aim/execute 的 OMPL 轨迹直穿
   * 叶片（8/24 实拍末端激光已穿过 plant14 叶），盲螺旋 IK 解也无叶碰撞概念。
   * 此处把 t8_env.world 的 plant.obj（scale 2.0 @ (5.65,-2.25,0) yaw
   * 0.8078）加为 mesh 碰撞体。规划场景是共享的：patrol 的
   * /check_state_validity（_config_valid，_plan_joint_space / _path_safe /
   * _reachability_sweep 全部经过）会同步拒绝把工具埋进叶簇的位形——一个对象
   * 同时保护 aim 规划与盲螺旋（后者在 _config_valid/_path_safe 处截断跳段）。
   * 只加真实叶 mesh（不是 cfg radius 0.28 球）：球会禁止一切"叶上 5cm"的
   * 瞄准目标。默认关（主 56 株 ranging_env 不经过此 bringup）；t8_bringup
   * 显式传 plant_leaf_collision:=true。 */
  if (!this->has_parameter("plant_leaf_collision")) {
    this->declare_parameter("plant_leaf_collision", false);
  }
  if (this->get_parameter("plant_leaf_collision").as_bool()) {
    try {
      const std::string pkg =
          ament_index_cpp::get_package_share_directory(
              "ur5e_gripper_moveit_config");
      const std::string obj = pkg + "/gazebo/meshes/plant/plant.obj";
      shape_msgs::msg::Mesh mesh;
      if (!load_obj_mesh(obj, 2.0, mesh)) {
        RCLCPP_WARN(this->get_logger(),
                    "plant leaf collision: could not load %s", obj.c_str());
      } else {
        if (!this->has_parameter("plant_leaf_poses")) {
          this->declare_parameter<std::vector<double>>(
              "plant_leaf_poses", {5.65, -2.25, 0.0, 0.8078});
        }
        const auto poses = this->get_parameter("plant_leaf_poses").as_double_array();
        if (poses.empty() || poses.size() % 4 != 0) {
          throw std::runtime_error("plant_leaf_poses requires x,y,z,yaw groups");
        }
        if (!this->has_parameter("plant_leaf_scales")) {
          this->declare_parameter<std::vector<double>>(
              "plant_leaf_scales", std::vector<double>(poses.size() / 4, 2.0));
        }
        const auto scales = this->get_parameter("plant_leaf_scales").as_double_array();
        if (scales.size() != poses.size() / 4) {
          throw std::runtime_error("plant_leaf_scales count does not match poses");
        }
        for (const double scale : scales) {
          if (!std::isfinite(scale) || scale <= 0.0) {
            throw std::runtime_error("plant_leaf_scales must be positive and finite");
          }
        }
        for (size_t i = 0; i < poses.size(); i += 4) {
        moveit_msgs::msg::CollisionObject plant;
        plant.id = i == 0 ? "plant14_leaf" : "station_leaf_" + std::to_string(i / 4);
        plant.header.frame_id = "world";
        plant.operation = moveit_msgs::msg::CollisionObject::ADD;
        plant.meshes.push_back(mesh);
        for (auto &vertex : plant.meshes.back().vertices) {
          vertex.x *= scales[i / 4] / 2.0;
          vertex.y *= scales[i / 4] / 2.0;
          vertex.z *= scales[i / 4] / 2.0;
        }
        geometry_msgs::msg::Pose pp;
        pp.position.x = poses[i];
        pp.position.y = poses[i + 1];
        pp.position.z = poses[i + 2];
        pp.orientation = yaw_quat(poses[i + 3]);
        plant.mesh_poses.push_back(pp);
        if (!planning_scene_interface_->applyCollisionObject(plant)) {
          throw std::runtime_error("could not apply plant leaf collision");
        }
        canonical_world_.push_back(plant);
        RCLCPP_INFO(this->get_logger(),
                    "added %s leaf mesh (%zu verts / %zu tris, scale %.3f, x=%.3f y=%.3f)",
                    plant.id.c_str(), mesh.vertices.size(), mesh.triangles.size(),
                    scales[i / 4], pp.position.x, pp.position.y);
        }
      }
    } catch (const std::exception &e) {
      RCLCPP_WARN(this->get_logger(),
                  "plant leaf collision: skipped (%s)", e.what());
    }
  }

  /* Expose motion capabilities as ROS services so a remote orchestration
   * node (e.g. Python) can drive the arm without embedding a main loop
   * in this C++ node. */
  laser_fire_pub_ = this->create_publisher<std_msgs::msg::Bool>("/laser_fire", 10);
  canonical_world_srv_ = this->create_service<moveit_msgs::srv::GetPlanningScene>(
      "canonical_collision_world",
      [this](const moveit_msgs::srv::GetPlanningScene::Request::SharedPtr,
             moveit_msgs::srv::GetPlanningScene::Response::SharedPtr response) {
        response->scene.name = "canonical_static_world_v1";
        response->scene.world.collision_objects = canonical_world_;
      });
  const auto passive = std::getenv("VISUAL_SERVOING_CAD88_PASSIVE");
  const auto scoped = std::getenv("B21_SCOPE_INIT_SCENE_ONLY");
  if (passive && std::string(passive) == "1" && scoped && std::string(scoped) == "1" &&
      get_parameter("use_sim_time").as_bool()) {
    planning_scene_interface_.reset();
    RCLCPP_INFO(get_logger(), "B21 bootstrap PlanningSceneInterface released");
  }
  initialize_scene_sync();
  const char *ready_candidate=std::getenv("VISUAL_SERVOING_READY_RETURN");
  ready_return_enabled_=declare_parameter<bool>("ready_return_enabled",ready_candidate && std::string(ready_candidate)=="1");
  ready_plan_srv_=create_service<std_srvs::srv::Trigger>("plan_ready_return",
      std::bind(&UR5eGripper::plan_ready_return_cb,this,std::placeholders::_1,std::placeholders::_2));

  plan_to_pose_srv_ = this->create_service<ur5e_gripper_control::srv::PlanToPose>(
      "plan_to_pose",
      std::bind(&UR5eGripper::plan_to_pose_cb, this,
                std::placeholders::_1, std::placeholders::_2));
  local_correction_srv_ = this->create_service<ur5e_gripper_control::srv::PlanToPose>(
      "plan_local_correction",
      std::bind(&UR5eGripper::plan_local_correction_cb, this,
                std::placeholders::_1, std::placeholders::_2));
  plan_cartesian_srv_ =
      this->create_service<ur5e_gripper_control::srv::PlanCartesianPath>(
          "plan_cartesian_path",
          std::bind(&UR5eGripper::plan_cartesian_path_cb, this,
                    std::placeholders::_1, std::placeholders::_2));
  execute_plan_srv_ = this->create_service<std_srvs::srv::Trigger>(
      "execute_plan",
      std::bind(&UR5eGripper::execute_plan_cb, this,
                std::placeholders::_1, std::placeholders::_2));
  abort_cb_group_ =
      this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  local_state_cb_group_ =
      this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  motion_status_cb_group_ =
      this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  if (!this->has_parameter("motion_stopped_velocity_tolerance"))
    this->declare_parameter<double>("motion_stopped_velocity_tolerance", .2);
  stopped_velocity_tolerance_ = this->get_parameter("motion_stopped_velocity_tolerance").as_double();
  if (!this->has_parameter("simulation_position_stop"))
    this->declare_parameter<bool>("simulation_position_stop", false);
  simulation_position_stop_ = this->get_parameter("simulation_position_stop").as_bool();
  if (simulation_position_stop_ && !this->get_parameter("use_sim_time").as_bool())
    throw std::runtime_error("position-derived stop evidence is simulation-only");
  if (!std::isfinite(stopped_velocity_tolerance_) || stopped_velocity_tolerance_ <= 0 ||
      stopped_velocity_tolerance_ > .2)
    throw std::runtime_error("motion stop velocity must not exceed the existing 0.2 rad/s controller limit");
  RCLCPP_INFO(this->get_logger(),
      "stop_policy velocity<=%.3f rad/s and position_span<=0.0005 rad over >=0.1s; source age<=0.1s",
      stopped_velocity_tolerance_);
  RCLCPP_INFO(this->get_logger(), "stop_policy simulation_position_stop=%s; controller limits unchanged",
              simulation_position_stop_ ? "true" : "false");
  rclcpp::SubscriptionOptions state_options;
  state_options.callback_group = local_state_cb_group_;
  local_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::SharedPtr message) {
        std::lock_guard<std::mutex> motion_lock(motion_mutex_);
        bool stopped = false;
        {
          std::lock_guard<std::mutex> lock(local_state_mutex_);
          const auto stamp = rclcpp::Time(message->header.stamp, RCL_ROS_TIME).nanoseconds();
          const auto group = move_group_->getRobotModel()->getJointModelGroup(PLANNING_GROUP);
          bool stationary = group && message->velocity.size() == message->name.size() &&
              local_correction::reject_state(message->name, message->position,
                  group->getVariableNames(), (this->now().nanoseconds() - stamp) * 1e-9).empty();
          maximum_state_speed_ = 0.;
          std::vector<double> arm_positions;
          if (stationary) {
            for (const auto &name : group->getVariableNames()) {
              const auto index = std::find(message->name.begin(), message->name.end(), name) - message->name.begin();
              maximum_state_speed_ = std::max(maximum_state_speed_, std::fabs(message->velocity[index]));
              arm_positions.push_back(message->position[index]);
              stationary = stationary && motion_control::stop_velocity_valid(
                  message->velocity[index], stopped_velocity_tolerance_, simulation_position_stop_);
            }
          }
          stopped_position_window_.observe(stamp, arm_positions, stationary);
          stopped_samples_ = static_cast<int>(stopped_position_window_.size());
          previous_state_stamp_ = stamp;
          local_joint_state_ = std::move(message);
          stopped = stopped_position_window_.stable() &&
              std::fabs((this->now().nanoseconds() - stamp) * 1e-9) <= .1;
        }
        if (ownership_.observe_stopped(stopped)) {
          executing_.store(false);
          execution_cancel_pending_.store(false);
          RCLCPP_INFO(this->get_logger(),
              "owned_execution stopped_and_released generation=%lu position_samples=%d sim_s=%.6f",
              static_cast<unsigned long>(ownership_.generation()), stopped_samples_, this->now().seconds());
          motion_changed_.notify_all();
        }
      }, state_options);
  action_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::Reentrant);
  execution_cancel_client_ =
      rclcpp_action::create_client<moveit_msgs::action::ExecuteTrajectory>(
          this, "execute_trajectory", action_cb_group_);
  joint_command_pub_ = this->create_publisher<trajectory_msgs::msg::JointTrajectory>(
      "/ur5e_arm_controller/joint_trajectory", 10);
  start_joint_srv_ = this->create_service<ur5e_gripper_control::srv::StartJointTrajectory>(
      "start_joint_trajectory", [this](const ur5e_gripper_control::srv::StartJointTrajectory::Request::SharedPtr request,
                                     ur5e_gripper_control::srv::StartJointTrajectory::Response::SharedPtr response) {
        moveit_msgs::msg::RobotTrajectory trajectory;
        trajectory.joint_trajectory = request->trajectory;
        response->success = start_owned(trajectory) != 0;
        response->message = response->success ? "owned trajectory accepted" : "motion busy, invalid trajectory or state";
      });
  idle_srv_ = this->create_service<std_srvs::srv::Trigger>(
      "motion_idle", [this](const std_srvs::srv::Trigger::Request::SharedPtr,
                            std_srvs::srv::Trigger::Response::SharedPtr response) {
        const bool fresh = state_fresh();
        std::lock_guard<std::mutex> lock(motion_mutex_);
        response->success = ownership_.owner() == motion_control::Owner::idle && fresh;
        response->message = response->success ? "no active execution; local handoff additionally requires stopped state"
                                             : "motion not confirmed idle";
      }, rmw_qos_profile_services_default, motion_status_cb_group_);
  stopped_srv_ = this->create_service<std_srvs::srv::Trigger>(
      "motion_stopped", [this](const std_srvs::srv::Trigger::Request::SharedPtr,
                                std_srvs::srv::Trigger::Response::SharedPtr response) {
        const bool stopped = state_stopped();
        const bool fresh = state_fresh();
        std::lock_guard<std::mutex> lock(motion_mutex_);
        response->success = ownership_.owner() == motion_control::Owner::idle && fresh && stopped;
        response->message = response->success ? "motion physically stopped with fresh state"
                                             : "motion is not idle, fresh, and physically stopped";
      }, rmw_qos_profile_services_default, motion_status_cb_group_);
  if (!this->has_parameter("local_servo_enabled"))
    this->declare_parameter<bool>("local_servo_enabled", false);
  local_servo_enabled_ = this->get_parameter("local_servo_enabled").as_bool();
  if (!this->has_parameter("local_command_min_interval_s"))
    this->declare_parameter<double>("local_command_min_interval_s", 0.);
  local_command_min_interval_s_ = this->get_parameter("local_command_min_interval_s").as_double();
  if (!motion_control::valid_forward_period(local_command_min_interval_s_) ||
      (local_command_min_interval_s_ > 0. && !this->get_parameter("use_sim_time").as_bool()))
    throw std::runtime_error("local forwarding cadence must be 0..0.05s and is simulation-only");
  RCLCPP_INFO(this->get_logger(), "local_command_min_interval_s=%.3f; source and safety checks unchanged",
              local_command_min_interval_s_);
  acquire_local_srv_ = this->create_service<std_srvs::srv::Trigger>(
      "acquire_local_control", [this](const std_srvs::srv::Trigger::Request::SharedPtr,
                                     std_srvs::srv::Trigger::Response::SharedPtr response) {
        const bool stopped = state_stopped();
        std::lock_guard<std::mutex> lock(motion_mutex_);
        response->success = scene_sync_safe_.load() && local_servo_enabled_ && this->get_parameter("use_sim_time").as_bool() &&
            ownership_.acquire(motion_control::Owner::local, stopped) != 0;
        if (response->success) {
          local_start_ns_ = this->now().nanoseconds();
          local_start_system_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::system_clock::now().time_since_epoch()).count();
          local_last_command_ = std::chrono::steady_clock::now();
          local_last_forwarded_ = local_last_command_ - std::chrono::milliseconds(100);
        }
        response->message = response->success ? "local control acquired" : "local disabled, busy or not stopped";
      });
  release_local_srv_ = this->create_service<std_srvs::srv::Trigger>(
      "release_local_control", [this](const std_srvs::srv::Trigger::Request::SharedPtr,
                                     std_srvs::srv::Trigger::Response::SharedPtr response) {
        std::uint64_t generation;
        {
          std::lock_guard<std::mutex> lock(motion_mutex_);
          generation = ownership_.generation();
          response->success = ownership_.owner() == motion_control::Owner::local &&
                              ownership_.stop(generation);
        }
        if (response->success) hold_local(generation);
        response->message = "local stop requested; motion_idle must confirm completion";
      });
  local_active_srv_ = this->create_service<std_srvs::srv::Trigger>(
      "local_control_active", [this](const std_srvs::srv::Trigger::Request::SharedPtr,
                                    std_srvs::srv::Trigger::Response::SharedPtr response) {
        const bool fresh = state_fresh();
        std::lock_guard<std::mutex> lock(motion_mutex_);
        const double command_age = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - local_last_command_).count();
        response->success = local_servo_enabled_ && fresh && ownership_.local_active() &&
            command_age <= .5;
        response->message = response->success ? "local control active" : "local control not confirmed";
        if (!response->success)
          RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
              "local_control_not_active owner=%d stopping=%s state_fresh=%s command_age_s=%.6f",
              static_cast<int>(ownership_.owner()), ownership_.stopping() ? "true" : "false",
              fresh ? "true" : "false", command_age);
      }, rmw_qos_profile_services_default, motion_status_cb_group_);
  local_command_sub_ = this->create_subscription<trajectory_msgs::msg::JointTrajectory>(
      "/motion/local_joint_trajectory", 10,
      std::bind(&UR5eGripper::local_command, this, std::placeholders::_1, std::placeholders::_2));
  local_watchdog_ = this->create_wall_timer(std::chrono::milliseconds(50), [this]() {
    bool expired = false;
    std::uint64_t generation;
    {
      std::lock_guard<std::mutex> lock(motion_mutex_);
      generation = ownership_.generation();
      expired = ownership_.owner() == motion_control::Owner::local && !ownership_.stopping() &&
          std::chrono::steady_clock::now() - local_last_command_ > std::chrono::milliseconds(500);
      if (expired) ownership_.stop(generation);
    }
    if (expired) {
      RCLCPP_WARN(this->get_logger(), "local command watchdog expired; stopping");
      hold_local(generation);
    }
  });
  abort_execution_srv_ = this->create_service<std_srvs::srv::Trigger>(
      "abort_execution",
      std::bind(&UR5eGripper::abort_execution_cb, this,
                std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, abort_cb_group_);
  go_ready_srv_ = this->create_service<std_srvs::srv::Trigger>(
      "go_ready",
      std::bind(&UR5eGripper::go_ready_cb, this,
                std::placeholders::_1, std::placeholders::_2));
  fire_srv_ = this->create_service<ur5e_gripper_control::srv::Fire>(
      "fire",
      std::bind(&UR5eGripper::fire_cb, this,
                std::placeholders::_1, std::placeholders::_2));
  RCLCPP_INFO(this->get_logger(),
              "Registered services: plan_to_pose, plan_cartesian_path, "
              "execute_plan, abort_execution, go_ready, fire");
}

void UR5eGripper::plan_to_pose_cb(
    const ur5e_gripper_control::srv::PlanToPose::Request::SharedPtr request,
    ur5e_gripper_control::srv::PlanToPose::Response::SharedPtr response) {
  ready_return_plan_=false;
  std::vector<double> target(request->target_pose.begin(), request->target_pose.end());
  RCLCPP_INFO(this->get_logger(),
              "#12 plan_to_pose target=[%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]",
              target[0], target[1], target[2], target[3], target[4], target[5]);
  moveit::planning_interface::MoveGroupInterface::Plan plan;
  if (plan_to_pose(target, plan, request->planner, request->plan_timeout_sec)) {
    last_plan_ = plan;
    has_last_plan_ = true;
    response->success = true;
    response->message = "planning succeeded, plan stored";
    const auto &traj = plan.trajectory_.joint_trajectory;
    if (!traj.points.empty()) {
      const auto &t = traj.points.back().time_from_start;
      response->ttraj_s = t.sec + t.nanosec * 1e-9;
    } else {
      response->ttraj_s = -1.0;
    }
    response->n_waypoints = static_cast<int32_t>(traj.points.size());
    log_plan_joint_metrics(this->get_logger(), "global", traj,
                           *move_group_->getRobotModel(), response->ttraj_s);
  } else {
    response->success = false;
    response->message = "planning failed";
    response->ttraj_s = -1.0;
    response->n_waypoints = -1;
  }
  RCLCPP_INFO(this->get_logger(), "plan_to_pose service: %s (ttraj=%.3f n_wp=%d)",
              response->message.c_str(), response->ttraj_s,
              response->n_waypoints);
}

void UR5eGripper::plan_local_correction_cb(
    const ur5e_gripper_control::srv::PlanToPose::Request::SharedPtr request,
    ur5e_gripper_control::srv::PlanToPose::Response::SharedPtr response) {
  ready_return_plan_=false;
  response->success = false;
  response->ttraj_s = -1.;
  response->n_waypoints = 0;
  has_last_plan_ = false;
  const auto reference_frame = move_group_->getPoseReferenceFrame();
  try {
    if (!scene_sync_safe_.load() || !this->get_parameter("use_sim_time").as_bool() ||
        execution_cancel_pending_.load() || request->target_pose.size() != 6 ||
        !std::all_of(request->target_pose.begin(), request->target_pose.end(),
                     [](double v) { return std::isfinite(v); }))
      throw std::runtime_error("invalid or unconfirmed local correction state");
    sensor_msgs::msg::JointState::SharedPtr joints;
    {
      std::lock_guard<std::mutex> lock(local_state_mutex_);
      joints = local_joint_state_;
    }
    if (!joints) throw std::runtime_error("local joint state unavailable");
    const auto model = move_group_->getRobotModel();
    const auto group = model->getJointModelGroup(PLANNING_GROUP);
    if (!group) throw std::runtime_error("local joint group unavailable");
    const double state_age =
        (this->now() - rclcpp::Time(joints->header.stamp, RCL_ROS_TIME)).seconds();
    const auto invalid_state = local_correction::reject_state(
        joints->name, joints->position, group->getVariableNames(), state_age);
    if (!invalid_state.empty()) throw std::runtime_error(invalid_state);
    const auto state = std::make_shared<moveit::core::RobotState>(model);
    state->setToDefaultValues();
    if (!moveit::core::jointStateToRobotState(*joints, *state))
      throw std::runtime_error("local joint state conversion failed");
    if (!update_floating_root(*state))
      throw std::runtime_error("local correction floating root unavailable or stale");
    state->update();
    const auto link = move_group_->getEndEffectorLink();
    if (!state || !state->getRobotModel()->getLinkModel("base_link") ||
        !state->getRobotModel()->getLinkModel(link))
      throw std::runtime_error("local correction current state unavailable");
    geometry_msgs::msg::Pose goal;
    goal.position.x = request->target_pose[0];
    goal.position.y = request->target_pose[1];
    goal.position.z = request->target_pose[2];
    tf2::Quaternion q;
    q.setRPY(request->target_pose[3], request->target_pose[4], request->target_pose[5]);
    q.normalize();
    goal.orientation.x = q.x(); goal.orientation.y = q.y();
    goal.orientation.z = q.z(); goal.orientation.w = q.w();
    const Eigen::Isometry3d current =
        state->getGlobalLinkTransform("base_link").inverse() *
        state->getGlobalLinkTransform(link);
    const Eigen::Vector3d point(goal.position.x, goal.position.y, goal.position.z);
    const Eigen::Quaterniond rotation(q.w(), q.x(), q.y(), q.z());
    if ((point - current.translation()).norm() > .05 ||
        Eigen::Quaterniond(current.rotation()).angularDistance(rotation) > .25)
      throw std::runtime_error("local correction exceeds pose bounds");
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    move_group_->setStartState(*state);
    move_group_->setPoseReferenceFrame("base_link");
    const double fraction = move_group_->computeCartesianPath(
        {goal}, .0025, 0., plan.trajectory_, true);
    move_group_->setPoseReferenceFrame(reference_frame);
    move_group_->setStartStateToCurrentState();
    if (fraction < 1. - 1e-6)
      throw std::runtime_error("incomplete collision-checked local path");
    robot_trajectory::RobotTrajectory trajectory(move_group_->getRobotModel(),
                                                 PLANNING_GROUP);
    trajectory.setRobotTrajectoryMsg(*state, plan.trajectory_);
    trajectory_processing::IterativeParabolicTimeParameterization timing;
    if (!timing.computeTimeStamps(trajectory, .30, .30))
      throw std::runtime_error("local trajectory timing failed");
    trajectory.getRobotTrajectoryMsg(plan.trajectory_);
    std::vector<std::vector<double>> positions;
    std::vector<double> times;
    for (const auto &p : plan.trajectory_.joint_trajectory.points) {
      positions.push_back(p.positions);
      times.push_back(p.time_from_start.sec + p.time_from_start.nanosec * 1e-9);
    }
    const auto rejected = local_correction::reject_path(fraction, positions, times);
    if (!rejected.empty()) throw std::runtime_error(rejected);
    std::vector<double> initial;
    state->copyJointGroupPositions(PLANNING_GROUP, initial);
    if (positions.front().size() != initial.size())
      throw std::runtime_error("local trajectory start dimension mismatch");
    for (size_t j = 0; j < initial.size(); ++j)
      if (std::fabs(positions.front()[j] - initial[j]) > .05)
        throw std::runtime_error("local trajectory start is not current state");
    last_plan_ = plan;
    has_last_plan_ = true;
    response->success = true;
    response->ttraj_s = times.back();
    response->n_waypoints = static_cast<int32_t>(positions.size());
    response->message = "bounded collision-checked local correction planned";
    log_plan_joint_metrics(this->get_logger(), "local", plan.trajectory_.joint_trajectory,
                           *model, response->ttraj_s);
    RCLCPP_INFO(this->get_logger(), "local_correction state_age_s=%.6f", state_age);
  } catch (const std::exception &e) {
    move_group_->setPoseReferenceFrame(reference_frame);
    move_group_->setStartStateToCurrentState();
    response->message = e.what();
  }
  RCLCPP_INFO(this->get_logger(), "local_correction: %s ttraj=%.3f n_wp=%d",
              response->message.c_str(), response->ttraj_s, response->n_waypoints);
}

void UR5eGripper::plan_cartesian_path_cb(
    const ur5e_gripper_control::srv::PlanCartesianPath::Request::SharedPtr request,
    ur5e_gripper_control::srv::PlanCartesianPath::Response::SharedPtr response) {
  ready_return_plan_=false;
  if (!scene_sync_safe_.load() || request->waypoints.empty()) {
    response->success = false;
    response->fraction = 0.0;
    response->message = "no waypoints";
    return;
  }
  const double eef_step = request->eef_step > 0.0 ? request->eef_step : 0.01;
  moveit::planning_interface::MoveGroupInterface::Plan plan;
  const double fraction = move_group_->computeCartesianPath(
      request->waypoints, eef_step, 0.0, plan.trajectory_,
      request->avoid_collisions);
  if (fraction > 0.0) {
    last_plan_ = plan;
    has_last_plan_ = true;
  }
  response->success = fraction > 0.0;
  response->fraction = fraction;
  response->message = (fraction > 0.0)
                          ? "cartesian path planned"
                          : "cartesian path planning failed (fraction=0)";
  RCLCPP_INFO(this->get_logger(),
              "plan_cartesian_path: %zu wps, fraction %.2f",
              request->waypoints.size(), fraction);
}

void UR5eGripper::execute_plan_cb(
    const std_srvs::srv::Trigger::Request::SharedPtr /*request*/,
    std_srvs::srv::Trigger::Response::SharedPtr response) {
  if (execution_cancel_pending_.load()) {
    response->success = false;
    response->message = "previous execution stop unconfirmed";
    return;
  }
  if (!has_last_plan_) {
    response->success = false;
    response->message = "no plan stored; call plan_to_pose first";
    RCLCPP_WARN(this->get_logger(), "execute_plan service: %s",
                response->message.c_str());
    return;
  }
  if (ready_return_plan_) {
    std::string reason;
    if(!ready_plan_still_current(reason)) {
      ready_return_plan_=false;has_last_plan_=false;
      response->success=false;response->message=reason;return;
    }
    ready_return_plan_=false;
  }
  const bool exec_ok = execute_plan(last_plan_);
  has_last_plan_ = false;
  bool confirmed_owner_abort;
  {
    std::lock_guard<std::mutex> lock(motion_mutex_);
    confirmed_owner_abort = ownership_.owner_abort_confirmed();
  }
  if (confirmed_owner_abort) {
    response->success = false;
    response->message = "execution aborted by /abort_execution";
    RCLCPP_INFO(this->get_logger(), "execute_plan service: %s",
                response->message.c_str());
    return;
  }
  response->success = exec_ok;
  response->message = exec_ok ? "execution succeeded"
      : (execution_cancel_pending_.load()
          ? "execution stop unconfirmed; motion remains locked" : "execution failed");
  RCLCPP_INFO(this->get_logger(), "execute_plan service: %s",
              response->message.c_str());
}

void UR5eGripper::abort_execution_cb(
    const std_srvs::srv::Trigger::Request::SharedPtr /*request*/,
    std_srvs::srv::Trigger::Response::SharedPtr response) {
  std::uint64_t generation;
  {
    std::lock_guard<std::mutex> lock(motion_mutex_);
    if (ownership_.owner() == motion_control::Owner::idle) {
      response->success = false;
      response->message = "no execution in progress";
      return;
    }
    generation = ownership_.generation();
  }
  stop_owned(generation, motion_control::StopOrigin::owner_request);
  response->success = true;
  response->message = "abort requested; execution will report aborted";
  RCLCPP_INFO(this->get_logger(), "abort_execution service: %s",
              response->message.c_str());
}

void UR5eGripper::go_ready_cb(
    const std_srvs::srv::Trigger::Request::SharedPtr /*request*/,
    std_srvs::srv::Trigger::Response::SharedPtr response) {
  if (!scene_sync_safe_.load() || execution_cancel_pending_.load()) {
    response->success = false;
    response->message = "previous execution stop unconfirmed";
    return;
  }
  {
    std::lock_guard<std::mutex> lock(motion_mutex_);
    if (ownership_.owner() != motion_control::Owner::idle) {
      response->success = false;
      response->message = "motion control already owned";
      return;
    }
  }
  move_group_->setNamedTarget("ready");
  moveit::planning_interface::MoveGroupInterface::Plan ready;
  const bool ec = move_group_->plan(ready) == moveit::core::MoveItErrorCode::SUCCESS &&
                  execute_plan(ready);
  response->success = ec;
  response->message =
      ec ? "moved to ready position" : "failed to move to ready position";
  RCLCPP_INFO(this->get_logger(), "go_ready service: %s",
              response->message.c_str());
}

void UR5eGripper::fire_cb(
    const ur5e_gripper_control::srv::Fire::Request::SharedPtr request,
    ur5e_gripper_control::srv::Fire::Response::SharedPtr response) {
  if (request->on) {
    if (!scene_sync_safe_.load()) { response->success = false; return; }
    std::lock_guard<std::mutex> lock(motion_mutex_);
    if (ownership_.stopping() || ownership_.owner() == motion_control::Owner::global) {
      response->success = false;
      return;
    }
  }
  std_msgs::msg::Bool msg;
  msg.data = request->on;
  laser_fire_pub_->publish(msg);
  response->success = true;
  RCLCPP_INFO(this->get_logger(), "fire service: laser %s",
              request->on ? "ON" : "OFF");
}


void UR5eGripper::str_list_2_double_list(const std::vector<std::string> &str_list,
                                         std::vector<std::vector<double>> &double_list) {
  double_list.clear();
  for (auto &pose_str : str_list) {
    std::vector<double> pose;
    std::stringstream ss(pose_str);
    std::string token;
    while (std::getline(ss, token, ',')) {
      pose.push_back(std::stod(token));
    }
    double_list.push_back(pose);
  }
}

void UR5eGripper::get_joint_target_positions(
    moveit::planning_interface::MoveGroupInterfacePtr move_group,
    const std::vector<double> &target_pose, const std::string &reference_frame,
    std::vector<double> &joint_target_positions) {
  assert(target_pose.size() == 6); // x, y, z, roll, pitch, yaw
  tf2::Quaternion quat;
  quat.setRPY(target_pose[3], target_pose[4], target_pose[5]);
  quat.normalize();
  geometry_msgs::msg::PoseStamped target_pose_stamped;
  target_pose_stamped.header.frame_id = reference_frame;
  target_pose_stamped.pose.position.x = target_pose[0];
  target_pose_stamped.pose.position.y = target_pose[1];
  target_pose_stamped.pose.position.z = target_pose[2];
  target_pose_stamped.pose.orientation.x = quat.x();
  target_pose_stamped.pose.orientation.y = quat.y();
  target_pose_stamped.pose.orientation.z = quat.z();
  target_pose_stamped.pose.orientation.w = quat.w();

  move_group->setJointValueTarget(target_pose_stamped);
  move_group->getJointValueTarget(joint_target_positions);
}

std::string UR5eGripper::tcp_hcr_seeded_ik(
    const geometry_msgs::msg::PoseStamped &pose, const std::vector<double> &current,
    std::vector<double> &endpoint) {
  endpoint.clear();
  const auto group = move_group_->getRobotModel()->getJointModelGroup(PLANNING_GROUP);
  if (!group || current.size() != group->getVariableCount())
    return "current joint state dimension mismatch";
  if (!ik_client_ || !ik_client_->wait_for_service(std::chrono::milliseconds(200)))
    return "compute_ik service unavailable";
  auto request = std::make_shared<moveit_msgs::srv::GetPositionIK::Request>();
  request->ik_request.group_name = PLANNING_GROUP;
  request->ik_request.pose_stamped = pose;
  request->ik_request.pose_stamped.header.stamp = this->now();
  request->ik_request.avoid_collisions = true;
  request->ik_request.timeout = rclcpp::Duration::from_seconds(.5);
  const auto &names = group->getVariableNames();
  request->ik_request.robot_state.joint_state.name = names;
  request->ik_request.robot_state.joint_state.position = current;
  request->ik_request.robot_state.is_diff = world_frame_planning_;
  request->ik_request.ik_link_name = move_group_->getEndEffectorLink();
  auto future = ik_client_->async_send_request(request);
  if (future.wait_for(std::chrono::milliseconds(750)) != std::future_status::ready) {
    ik_client_->remove_pending_request(future);
    return "compute_ik response timeout";
  }
  const auto response = future.get();
  if (!response)
    return "compute_ik empty response";
  if (response->error_code.val != moveit_msgs::msg::MoveItErrorCodes::SUCCESS)
    return "compute_ik rejected with MoveIt error " + std::to_string(response->error_code.val);
  const auto &solution = response->solution.joint_state;
  if (solution.name.size() != solution.position.size())
    return "compute_ik invalid solution dimensions";
  endpoint.reserve(names.size());
  for (const auto &name : names) {
    const auto found = std::find(solution.name.begin(), solution.name.end(), name);
    if (found == solution.name.end()) return "compute_ik solution missing arm joint";
    const auto index = static_cast<size_t>(std::distance(solution.name.begin(), found));
    endpoint.push_back(solution.position[index]);
  }
  return {};
}

bool UR5eGripper::plan_to_pose(
    const std::vector<double> &target_pose,
    moveit::planning_interface::MoveGroupInterface::Plan &out_plan,
    const std::string &planner, double plan_timeout_sec) {
  if (!scene_sync_safe_.load() || target_pose.size() != 6) return false;
  tf2::Quaternion quat;
  quat.setRPY(target_pose[3], target_pose[4], target_pose[5]);
  quat.normalize();
  geometry_msgs::msg::PoseStamped ps;
  ps.header.frame_id = "base_link";
  ps.pose.position.x = target_pose[0];
  ps.pose.position.y = target_pose[1];
  ps.pose.position.z = target_pose[2];
  ps.pose.orientation.x = quat.x();
  ps.pose.orientation.y = quat.y();
  ps.pose.orientation.z = quat.z();
  ps.pose.orientation.w = quat.w();
  const bool force_planner = !planner.empty();
  const bool closest_current_tcp_hcr = tcp_hcr_closest_current_ik_enabled_ &&
      planner == "RRTConnectkConfigDefault";
  const double original_request_budget_s = plan_timeout_sec;
  const auto request_started = std::chrono::steady_clock::now();
  if (closest_current_tcp_hcr && plan_timeout_sec > 0. && plan_timeout_sec <= .95) {
    RCLCPP_WARN(this->get_logger(), "TCP-HCR seeded IK budget insufficient");
    return false;
  }
  std::vector<double> observed_seed;
  if (closest_current_tcp_hcr) {
    sensor_msgs::msg::JointState::SharedPtr joints;
    {
      std::lock_guard<std::mutex> lock(local_state_mutex_);
      joints = local_joint_state_;
    }
    const auto group = move_group_->getRobotModel()->getJointModelGroup(PLANNING_GROUP);
    if (!joints || !group) return false;
    const double age = (this->now() - rclcpp::Time(joints->header.stamp, RCL_ROS_TIME)).seconds();
    const auto seed_error = tcp_hcr_joint_branch::ordered_current_seed(
        joints->name, joints->position, group->getVariableNames(), age, observed_seed);
    if (!seed_error.empty()) {
      RCLCPP_WARN(this->get_logger(), "TCP-HCR observed seed rejected: %s", seed_error.c_str());
      return false;
    }
    const auto &current = observed_seed;
    std::vector<double> seeded_endpoint;
    const auto ik_reason = tcp_hcr_seeded_ik(ps, current, seeded_endpoint);
    if (!ik_reason.empty()) {
      RCLCPP_WARN(this->get_logger(), "TCP-HCR closest-current IK endpoint rejected: %s",
                  ik_reason.c_str());
      return false;
    }
    if (tcp_hcr_equivalent_ik_enabled_) {
      const auto raw_endpoint = seeded_endpoint;
      const auto &names = group->getVariableNames();
      for (size_t i = 0; i < names.size(); ++i) {
        const auto *joint = move_group_->getRobotModel()->getJointOfVariable(names[i]);
        const auto &bounds = move_group_->getRobotModel()->getVariableBounds(names[i]);
        if (!joint || joint->getType() != moveit::core::JointModel::REVOLUTE ||
            joint->getVariableCount() != 1 || joint->getMimic() || !bounds.position_bounded_)
          return false;
        if (!tcp_hcr_joint_branch::nearest_bounded_equivalent(
                current[i], raw_endpoint[i], bounds.min_position_, bounds.max_position_,
                seeded_endpoint[i])) return false;
      }
      moveit::core::RobotState raw_state(move_group_->getRobotModel());
      raw_state.setToDefaultValues();
      raw_state.setJointGroupPositions(group, raw_endpoint);
      raw_state.update();
      auto equivalent_state = raw_state;
      equivalent_state.setJointGroupPositions(group, seeded_endpoint);
      equivalent_state.update();
      for (const auto *link : move_group_->getRobotModel()->getLinkModels()) {
        if (!raw_state.getGlobalLinkTransform(link).matrix().isApprox(
                equivalent_state.getGlobalLinkTransform(link).matrix(), 1e-9)) {
          RCLCPP_WARN(this->get_logger(), "TCP-HCR equivalent target FK mismatch");
          return false;
        }
      }
      std::ostringstream record;
      record << std::setprecision(17) << "{\"current\":[";
      for (size_t i=0; i<current.size(); ++i) record << (i ? "," : "") << current[i];
      record << "],\"raw\":[";
      for (size_t i=0; i<raw_endpoint.size(); ++i) record << (i ? "," : "") << raw_endpoint[i];
      record << "],\"selected\":[";
      for (size_t i=0; i<seeded_endpoint.size(); ++i) record << (i ? "," : "") << seeded_endpoint[i];
      record << "],\"all_link_fk_verified\":true}";
      RCLCPP_INFO(this->get_logger(), "TCP_HCR_EQUIVALENT_TARGET %s", record.str().c_str());
    }
    const auto reason = tcp_hcr_joint_branch::reject_seeded_endpoint(
        current, seeded_endpoint, tcp_hcr_closest_current_ik_max_joint_delta_rad_);
    moveit::core::RobotState endpoint(move_group_->getRobotModel());
    if (!reason.empty() || !group || seeded_endpoint.size() != group->getVariableCount()) {
      RCLCPP_WARN(this->get_logger(),
                  "TCP-HCR closest-current IK endpoint rejected: %s",
                  reason.empty() ? "IK group/dimension mismatch" : reason.c_str());
      move_group_->clearPoseTargets();
      return false;
    }
    endpoint.setToDefaultValues();
    endpoint.setJointGroupPositions(group, seeded_endpoint);
    endpoint.update();
    if (!endpoint.satisfiesBounds(group)) {
      RCLCPP_WARN(this->get_logger(),
                  "TCP-HCR closest-current IK endpoint rejected: violates joint bounds");
      move_group_->clearPoseTargets();
      return false;
    }
    move_group_->clearPoseTargets();
    move_group_->setJointValueTarget(seeded_endpoint);
  } else {
    move_group_->setPoseTarget(ps);
  }
  if (closest_current_tcp_hcr) {
    const double spent = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - request_started).count();
    plan_timeout_sec = (plan_timeout_sec > 0. ? plan_timeout_sec : default_planning_time_) - spent;
    if (plan_timeout_sec <= 0. || !state_fresh()) return false;
  }
  const bool override_timeout = plan_timeout_sec > 0.0;
  auto plan_once = [&](moveit::planning_interface::MoveGroupInterface::Plan &candidate,
                       const char *stage) {
    std::vector<double> initial;
    sensor_msgs::msg::JointState::SharedPtr diagnostic_state;
    {
      std::lock_guard<std::mutex> lock(local_state_mutex_);
      diagnostic_state = local_joint_state_;
    }
    const auto diagnostic_group = move_group_->getRobotModel()->getJointModelGroup(PLANNING_GROUP);
    if (diagnostic_state && diagnostic_group) {
      const double age = (this->now() - rclcpp::Time(
          diagnostic_state->header.stamp, RCL_ROS_TIME)).seconds();
      tcp_hcr_joint_branch::ordered_current_seed(
          diagnostic_state->name, diagnostic_state->position,
          diagnostic_group->getVariableNames(), age, initial);
    }
    const auto started = std::chrono::steady_clock::now();
    const auto code = move_group_->plan(candidate);
    const auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    const auto &trajectory = candidate.trajectory_.joint_trajectory;
    double returned_duration = -1.;
    if (code == moveit::core::MoveItErrorCode::SUCCESS && !trajectory.points.empty()) {
      const auto &last = trajectory.points.back().time_from_start;
      returned_duration = last.sec + last.nanosec * 1e-9;
    }
    std::ostringstream diagnostic;
    diagnostic << std::setprecision(17)
        << "{\"stage\":\"" << stage << "\",\"planner\":\""
        << move_group_->getPlannerId() << "\",\"request_planner\":\"" << planner
        << "\",\"request_budget_s\":" << original_request_budget_s
        << ",\"applied_plan_budget_s\":" << move_group_->getPlanningTime()
        << ",\"wall_s\":" << elapsed << ",\"initial_q\":[";
    for (size_t i = 0; i < initial.size(); ++i) {
      if (i) diagnostic << ',';
      diagnostic << initial[i];
    }
    diagnostic << "],\"moveit_error_val\":" << code.val
        << ",\"success\":"
        << (code == moveit::core::MoveItErrorCode::SUCCESS ? "true" : "false")
        << ",\"returned_duration_s\":";
    if (returned_duration >= 0.) diagnostic << returned_duration;
    else diagnostic << "null";
    diagnostic << '}';
    RCLCPP_INFO(this->get_logger(), "PLAN_ATTEMPT_DIAGNOSTIC %s",
                diagnostic.str().c_str());
    return code;
  };
  auto restore_overrides = [&]() {
    if (force_planner) move_group_->setPlannerId("");
    if (override_timeout) move_group_->setPlanningTime(default_planning_time_);
  };
  if (force_planner) move_group_->setPlannerId(planner);
  if (override_timeout) move_group_->setPlanningTime(plan_timeout_sec);

  if (force_planner) {
    moveit::planning_interface::MoveGroupInterface::Plan cand;
    const bool ok =
        (plan_once(cand, "forced_planner") == moveit::core::MoveItErrorCode::SUCCESS);
    restore_overrides();
    if (ok) out_plan = cand;
    return ok;
  }

  auto base_disp = [](const moveit::planning_interface::MoveGroupInterface::Plan &p) {
    const auto &traj = p.trajectory_.joint_trajectory;
    if (traj.points.size() < 2) return 0.0;
    const auto &a = traj.points.front().positions;
    const auto &b = traj.points.back().positions;
    double d = 0.0;
    for (size_t i = 0; i < 3 && i < a.size() && i < b.size(); ++i)
      d += std::fabs(b[i] - a[i]);
    return d;
  };
  auto is_ok = [](moveit::core::MoveItErrorCode code) {
    return code == moveit::core::MoveItErrorCode::SUCCESS;
  };

  bool ok = false;
  {
    moveit::planning_interface::MoveGroupInterface::Plan best;
    ok = is_ok(plan_once(best, "default_initial"));
    constexpr double BASE_MOTION_MAX = 0.6;  // 基座三关节总位移阈值 (rad)
    if (ok) {
      double best_disp = base_disp(best);
      if (best_disp > BASE_MOTION_MAX) {
        move_group_->setPlannerId("RRTConnectkConfigDefault");
        for (int attempt = 0; attempt < 4; ++attempt) {
          moveit::planning_interface::MoveGroupInterface::Plan cand;
          if (is_ok(plan_once(cand, "base_displacement_retry"))) {
            double d = base_disp(cand);
            if (d < best_disp) {
              best = cand;
              best_disp = d;
            }
          }
          if (best_disp <= BASE_MOTION_MAX) break;  // 已满足，不再重试
        }
        move_group_->setPlannerId("");  // 复位到默认规划器
        RCLCPP_INFO(this->get_logger(),
                    "plan_to_pose: base-joint displacement %.2f rad (threshold %.2f)",
                    best_disp, BASE_MOTION_MAX);
      }
      out_plan = best;
    } else {
      move_group_->setPlannerId("RRTConnectkConfigDefault");
      for (int attempt = 0; attempt < 8; ++attempt) {
        moveit::planning_interface::MoveGroupInterface::Plan cand;
        if (is_ok(plan_once(cand, "default_fallback_rrtconnect"))) {
          move_group_->setPlannerId("");
          RCLCPP_INFO(this->get_logger(),
                      "plan_to_pose: RRTstar failed, RRTConnect succeeded on "
                      "attempt %d", attempt + 1);
          out_plan = cand;
          ok = true;
          break;
        }
      }
      if (!ok) {
        move_group_->setPlannerId("");
        RCLCPP_WARN(this->get_logger(),
                    "plan_to_pose: RRTstar + %d RRTConnect attempts all failed",
                    8);
      }
    }
  }
  restore_overrides();
  return ok;
}

bool UR5eGripper::execute_plan(
    const moveit::planning_interface::MoveGroupInterface::Plan &plan) {
  const auto generation = start_owned(plan.trajectory_);
  if (!generation) return false;
  const auto &end = plan.trajectory_.joint_trajectory.points.back().time_from_start;
  const double duration = end.sec + end.nanosec * 1e-9;
  const auto deadline = std::chrono::steady_clock::now() +
      std::chrono::duration<double>(std::max(30., 40. * duration + 10.));
  auto stop_deadline = std::chrono::steady_clock::time_point::max();
  std::unique_lock<std::mutex> lock(motion_mutex_);
  while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline) {
    if (result_generation_ == generation && ownership_.owner() == motion_control::Owner::idle)
      return execution_success_;
    motion_changed_.wait_for(lock, std::chrono::milliseconds(50));
    if (ownership_.stopping()) {
      if (stop_deadline == std::chrono::steady_clock::time_point::max())
        stop_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      if (std::chrono::steady_clock::now() >= stop_deadline) {
        bool have_state = false, stable = false;
        double age = 0.;
        std::size_t samples = 0;
        {
          std::lock_guard<std::mutex> state_lock(local_state_mutex_);
          have_state = static_cast<bool>(local_joint_state_);
          stable = stopped_position_window_.stable();
          samples = stopped_position_window_.size();
          if (have_state)
            age = (this->now() - rclcpp::Time(local_joint_state_->header.stamp, RCL_ROS_TIME)).seconds();
        }
        RCLCPP_ERROR(this->get_logger(),
            "owned_execution stop_wait_expired generation=%lu terminal_seen=%s owner=%d state_present=%s state_age_s=%.6f position_samples=%zu position_stable=%s sim_s=%.6f",
            static_cast<unsigned long>(generation), ownership_.terminal_received() ? "true" : "false",
            static_cast<int>(ownership_.owner()), have_state ? "true" : "false", age, samples,
            stable ? "true" : "false", this->now().seconds());
        return false;
      }
    }
  }
  lock.unlock();
  stop_owned(generation, motion_control::StopOrigin::internal_timeout);
  return false;
}

bool UR5eGripper::state_stopped() {
  std::lock_guard<std::mutex> lock(local_state_mutex_);
  if (!local_joint_state_) return false;
  const double age = (this->now() - rclcpp::Time(local_joint_state_->header.stamp, RCL_ROS_TIME)).seconds();
  const bool stopped = stopped_position_window_.stable() && std::isfinite(age) && std::fabs(age) <= .1;
  if (!stopped) RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
      "motion_state_not_stopped samples=%d age=%.6f names=%zu positions=%zu velocities=%zu max_speed=%.6f",
      stopped_samples_, age, local_joint_state_->name.size(), local_joint_state_->position.size(),
      local_joint_state_->velocity.size(), maximum_state_speed_);
  return stopped;
}

bool UR5eGripper::state_fresh() {
  std::lock_guard<std::mutex> lock(local_state_mutex_);
  if (!local_joint_state_) return false;
  const auto group = move_group_->getRobotModel()->getJointModelGroup(PLANNING_GROUP);
  if (!group) return false;
  return local_correction::reject_state(local_joint_state_->name, local_joint_state_->position,
      group->getVariableNames(), (this->now()-rclcpp::Time(local_joint_state_->header.stamp, RCL_ROS_TIME)).seconds()).empty();
}

std::uint64_t UR5eGripper::start_owned(const moveit_msgs::msg::RobotTrajectory &trajectory) {
  if (!scene_sync_safe_.load()) return 0;
  const auto &joint = trajectory.joint_trajectory;
  const auto group = move_group_->getRobotModel()->getJointModelGroup(PLANNING_GROUP);
  if (!group || joint.points.empty() || !trajectory.multi_dof_joint_trajectory.points.empty() ||
      !execution_cancel_client_->action_server_is_ready()) {
    RCLCPP_WARN(this->get_logger(), "owned_execution rejected: empty trajectory/group or action server unavailable");
    return 0;
  }
  const auto &required = group->getVariableNames();
  if (joint.joint_names.size() != required.size() ||
      std::set<std::string>(joint.joint_names.begin(), joint.joint_names.end()) !=
      std::set<std::string>(required.begin(), required.end())) {
    RCLCPP_WARN(this->get_logger(), "owned_execution rejected: joint names %zu required %zu",
                joint.joint_names.size(), required.size());
    return 0;
  }
  double previous = -1.;
  for (const auto &point : joint.points) {
    const double time = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9;
    if (!std::isfinite(time) || time < 0 || time <= previous ||
        point.positions.size() != required.size() ||
        !std::all_of(point.positions.begin(), point.positions.end(), [](double x) { return std::isfinite(x); })) {
      RCLCPP_WARN(this->get_logger(), "owned_execution rejected: point time=%.6f previous=%.6f positions=%zu",
                  time, previous, point.positions.size());
      return 0;
    }
    previous = time;
  }
  if (previous <= 0.) return 0;
  bool stopped = state_fresh();
  const auto fresh_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (!stopped && rclcpp::ok() && std::chrono::steady_clock::now() < fresh_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    stopped = state_fresh();
  }
  std::uint64_t generation;
  {
    std::lock_guard<std::mutex> lock(motion_mutex_);
    generation = ownership_.acquire(motion_control::Owner::global, stopped);
    if (!generation) {
      RCLCPP_WARN(this->get_logger(), "owned_execution rejected: stopped=%s owner=%d",
                  stopped ? "true" : "false", static_cast<int>(ownership_.owner()));
      return 0;
    }
    executing_.store(true);
    execution_goal_.reset();
  }
  moveit_msgs::action::ExecuteTrajectory::Goal goal;
  goal.trajectory = trajectory;
  rclcpp_action::Client<moveit_msgs::action::ExecuteTrajectory>::SendGoalOptions options;
  options.goal_response_callback = [this, generation](auto handle) {
    bool cancel = false;
    motion_control::StopOrigin stop_origin = motion_control::StopOrigin::terminal_fault;
    {
      std::lock_guard<std::mutex> lock(motion_mutex_);
      if (!ownership_.owns(generation)) return;
      execution_goal_ = handle;
      if (!handle) {
        stop_origin = motion_control::StopOrigin::terminal_fault;
      }
      cancel = handle && ownership_.stopping();
      if (cancel) stop_origin = ownership_.stop_origin();
    }
    RCLCPP_INFO(this->get_logger(),
        "owned_execution accepted generation=%lu accepted=%s goal=%s sim_s=%.6f",
        static_cast<unsigned long>(generation), handle ? "true" : "false",
        handle ? rclcpp_action::to_string(handle->get_goal_id()).c_str() : "none", this->now().seconds());
    motion_changed_.notify_all();
    if (!handle) stop_owned(generation, stop_origin);
    if (cancel) stop_owned(generation, stop_origin);
  };
  options.result_callback = [this, generation](const auto &result) {
    bool request_stop = false;
    motion_control::StopOrigin stop_origin = motion_control::StopOrigin::terminal_fault;
    {
      std::lock_guard<std::mutex> lock(motion_mutex_);
      if (!ownership_.owns(generation)) return;
      motion_control::TerminalStatus terminal = motion_control::TerminalStatus::none;
      if (result.code == rclcpp_action::ResultCode::SUCCEEDED) {
        terminal = motion_control::TerminalStatus::succeeded;
      } else if (result.code == rclcpp_action::ResultCode::ABORTED) {
        terminal = motion_control::TerminalStatus::aborted;
      } else if (result.code == rclcpp_action::ResultCode::CANCELED) {
        terminal = motion_control::TerminalStatus::canceled;
      }
      if (terminal == motion_control::TerminalStatus::none) {
        request_stop = true;
      } else {
        if (!ownership_.terminal(generation, terminal)) return;
        result_generation_ = generation;
        execution_success_ = terminal == motion_control::TerminalStatus::succeeded &&
            result.result && result.result->error_code.val == moveit_msgs::msg::MoveItErrorCodes::SUCCESS;
        if (execution_success_ && ownership_.release_completed_global()) {
          executing_.store(false);
          execution_cancel_pending_.store(false);
        } else if (!ownership_.stopping()) {
          request_stop = true;
        }
      }
      execution_goal_.reset();
    }
    RCLCPP_INFO(this->get_logger(), "owned_execution result generation=%lu code=%d moveit_code=%d sim_s=%.6f",
                static_cast<unsigned long>(generation), static_cast<int>(result.code),
                result.result ? result.result->error_code.val : 0, this->now().seconds());
    motion_changed_.notify_all();
    if (request_stop) stop_owned(generation, stop_origin);
  };
  try {
    auto accepted = execution_cancel_client_->async_send_goal(goal, options);
    if (accepted.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
      stop_owned(generation, motion_control::StopOrigin::internal_timeout);
      return 0;
    }
    if (!accepted.get()) return 0;
  } catch (const std::exception &e) {
    RCLCPP_ERROR(this->get_logger(), "owned execution request failed: %s", e.what());
    stop_owned(generation, motion_control::StopOrigin::terminal_fault);
    return 0;
  }
  return generation;
}

void UR5eGripper::stop_owned(std::uint64_t expected_generation,
                             motion_control::StopOrigin origin) {
  rclcpp_action::ClientGoalHandle<moveit_msgs::action::ExecuteTrajectory>::SharedPtr handle;
  bool local;
  std::uint64_t generation;
  {
    std::lock_guard<std::mutex> lock(motion_mutex_);
    if (expected_generation && !ownership_.owns(expected_generation)) return;
    generation = ownership_.generation();
    local = ownership_.owner() == motion_control::Owner::local;
    const bool already_stopping = ownership_.stopping();
    if (!ownership_.stop(ownership_.generation(), origin)) return;
    RCLCPP_INFO(this->get_logger(),
        "owned_execution stop_request generation=%lu origin=%d owner=%d terminal_seen=%s sim_s=%.6f",
        static_cast<unsigned long>(generation), static_cast<int>(ownership_.stop_origin()),
        static_cast<int>(ownership_.owner()), ownership_.terminal_received() ? "true" : "false", this->now().seconds());
    execution_cancel_pending_.store(true);
    handle = execution_goal_;
    if (!local) {
      if (!already_stopping) {
        std::lock_guard<std::mutex> state_lock(local_state_mutex_);
        stopped_position_window_ = motion_control::PositionWindow();
      }
      move_group_->stop();
    }
  }
  std_msgs::msg::Bool off;
  off.data = false;
  laser_fire_pub_->publish(off);
  if (local) { hold_local(generation); return; }
  if (handle) {
    try {
      execution_cancel_client_->async_cancel_goal(handle, [this, generation](const auto response) {
        RCLCPP_INFO(this->get_logger(),
            "owned_execution cancel_ack generation=%lu accepted=%s return_code=%d sim_s=%.6f; terminal still required",
            static_cast<unsigned long>(generation), response && response->return_code == 0 ? "true" : "false",
            response ? static_cast<int>(response->return_code) : -1, this->now().seconds());
      });
    } catch (const std::exception &e) {
      RCLCPP_ERROR(this->get_logger(), "owned execution cancel failed: %s", e.what());
    }
  }
}

void UR5eGripper::hold_local(std::uint64_t generation) {
  std::lock_guard<std::mutex> motion_lock(motion_mutex_);
  if (!ownership_.needs_local_hold(generation)) return;
  std_msgs::msg::Bool off;
  off.data = false;
  laser_fire_pub_->publish(off);
  sensor_msgs::msg::JointState::SharedPtr state;
  {
    std::lock_guard<std::mutex> lock(local_state_mutex_);
    state = local_joint_state_;
  }
  if (!state || !state_fresh()) return;
  trajectory_msgs::msg::JointTrajectory hold;
  hold.joint_names = move_group_->getRobotModel()->getJointModelGroup(PLANNING_GROUP)->getVariableNames();
  trajectory_msgs::msg::JointTrajectoryPoint point;
  for (const auto &name : hold.joint_names) {
    const auto it = std::find(state->name.begin(), state->name.end(), name);
    if (it == state->name.end() || static_cast<size_t>(it - state->name.begin()) >= state->position.size()) return;
    point.positions.push_back(state->position[it - state->name.begin()]);
  }
  point.velocities.assign(hold.joint_names.size(), 0.);
  point.time_from_start.nanosec = 100000000;
  hold.points.push_back(point);
  joint_command_pub_->publish(hold);
  {
    std::lock_guard<std::mutex> lock(local_state_mutex_);
    stopped_position_window_ = motion_control::PositionWindow();
  }
  ownership_.local_hold_sent(generation);
}

void UR5eGripper::local_command(const trajectory_msgs::msg::JointTrajectory::SharedPtr message,
                              const rclcpp::MessageInfo &info) {
  std::unique_lock<std::mutex> lock(motion_mutex_);
  if (ownership_.owner() != motion_control::Owner::local || ownership_.stopping()) return;
  const auto stamp = rclcpp::Time(message->header.stamp, RCL_ROS_TIME).nanoseconds();
  const auto system_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
  bool valid = motion_control::local_stamp_valid(stamp, this->now().nanoseconds(), local_start_ns_,
                  info.get_rmw_message_info().source_timestamp, system_ns, local_start_system_ns_) &&
               !message->points.empty() && message->joint_names.size() == 6;
  const auto group = move_group_->getRobotModel()->getJointModelGroup(PLANNING_GROUP);
  const auto &names = group->getVariableNames();
  valid = valid && std::set<std::string>(names.begin(), names.end()) ==
      std::set<std::string>(message->joint_names.begin(), message->joint_names.end());
  sensor_msgs::msg::JointState::SharedPtr state;
  {
    std::lock_guard<std::mutex> state_lock(local_state_mutex_);
    state = local_joint_state_;
  }
  valid = valid && state_fresh();
  std::vector<double> current;
  if (valid) {
    for (const auto &name : message->joint_names) {
      const auto index = std::find(state->name.begin(), state->name.end(), name) - state->name.begin();
      current.push_back(state->position[index]);
    }
  }
  std::vector<motion_control::LocalPoint> points;
  for (const auto &point : message->points) {
    const double time = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9;
    points.push_back({time, point.positions, point.velocities, point.accelerations, point.effort});
  }
  const auto rejection = motion_control::reject_local_points(points, current);
  valid = valid && rejection.empty();
  if (valid) {
    for (const auto &point : points) {
      for (size_t j = 0; j < message->joint_names.size(); ++j) {
        const auto &bounds = move_group_->getRobotModel()->getVariableBounds(message->joint_names[j]);
        valid = valid && (!bounds.position_bounded_ ||
            (point.positions[j] >= bounds.min_position_ && point.positions[j] <= bounds.max_position_));
      }
    }
  }
  if (!valid) {
    const auto generation = ownership_.generation();
    ownership_.stop(generation);
    lock.unlock();
    RCLCPP_ERROR(this->get_logger(), "invalid or stale local command; stopping: %s", rejection.c_str());
    hold_local(generation);
    return;
  }
  local_last_command_ = std::chrono::steady_clock::now();
  if (!motion_control::local_forward_due(std::chrono::duration<double>(
          local_last_command_ - local_last_forwarded_).count(), local_command_min_interval_s_))
    return;
  local_last_forwarded_ = local_last_command_;
  joint_command_pub_->publish(*message);
}

bool UR5eGripper::plan_and_execute_joints(const std::vector<double> &joint_values) {
  if (joint_values.size() != 6) {
    RCLCPP_ERROR(this->get_logger(),
                 "plan_and_execute_joints: expected 6 values, got %zu",
                 joint_values.size());
    return false;
  }
  move_group_->setJointValueTarget(joint_values);
  moveit::planning_interface::MoveGroupInterface::Plan plan;
  bool success = (move_group_->plan(plan) == moveit::core::MoveItErrorCode::SUCCESS);
  if (!success) {
    RCLCPP_ERROR(this->get_logger(), "Failed to plan to joint target");
    return false;
  }
  move_group_->execute(plan);
  return true;
}

void UR5eGripper::set_end_effector_link(const std::string &link_name) {
  move_group_->setEndEffectorLink(link_name);
  RCLCPP_INFO(this->get_logger(), "End-effector link set to '%s'",
              link_name.c_str());
}

bool UR5eGripper::plan_and_execute(const std::vector<double> &target_pose) {
  if (target_pose.size() != 6) {
    auto cur = move_group_->getCurrentJointValues();
    move_group_->setJointValueTarget(cur);
  } else {
    tf2::Quaternion quat;
    quat.setRPY(target_pose[3], target_pose[4], target_pose[5]);
    quat.normalize();
    geometry_msgs::msg::PoseStamped ps;
    ps.header.frame_id = "base_link";
    ps.pose.position.x = target_pose[0];
    ps.pose.position.y = target_pose[1];
    ps.pose.position.z = target_pose[2];
    ps.pose.orientation.x = quat.x();
    ps.pose.orientation.y = quat.y();
    ps.pose.orientation.z = quat.z();
    ps.pose.orientation.w = quat.w();
    move_group_->setPoseTarget(ps);
  }

  moveit::planning_interface::MoveGroupInterface::Plan plan;
  bool success_plan = (move_group_->plan(plan) == moveit::core::MoveItErrorCode::SUCCESS);
  if (success_plan) {
    move_group_->execute(plan);
  } else {
    RCLCPP_ERROR(this->get_logger(), "Failed to plan");
    return false;
  }
  return true;
}

void UR5eGripper::get_cube_pose(const std::string &from_frame, const std::string &to_frame,
                                std::vector<double> &cube_pose) {
  cube_pose.clear();
  geometry_msgs::msg::TransformStamped tf_msg;
  try {
    tf_msg = tf_buffer_->lookupTransform(from_frame, to_frame, tf2::TimePointZero);
  } catch (tf2::TransformException &ex) {
    RCLCPP_DEBUG(this->get_logger(), "tf lookup %s->%s: %s",
                 from_frame.c_str(), to_frame.c_str(), ex.what());
    return;
  }
  cube_pose.push_back(tf_msg.transform.translation.x);
  cube_pose.push_back(tf_msg.transform.translation.y);
  cube_pose.push_back(tf_msg.transform.translation.z);
  cube_pose.push_back(0);
  cube_pose.push_back(0);
  cube_pose.push_back(0);
}

moveit::core::MoveItErrorCode UR5eGripper::go_to_ready_position() {
  move_group_->setNamedTarget("ready");
  return move_group_->move();
}
