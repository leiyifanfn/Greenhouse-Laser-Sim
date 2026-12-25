#include "ur5e_gripper_control/ur5e_gripper.h"
#include "ur5e_gripper_control/tcp_hcr_joint_branch_guard.h"
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_state/conversions.h>
#include <moveit/robot_trajectory/robot_trajectory.h>
#include <moveit/trajectory_processing/iterative_time_parameterization.h>
#include <moveit_msgs/msg/planning_scene_components.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <future>
#include <sstream>
#include <stdexcept>

moveit_msgs::msg::PlanningScene UR5eGripper::read_ready_scene() {
  auto request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
  using C = moveit_msgs::msg::PlanningSceneComponents;
  request->components.components = C::SCENE_SETTINGS | C::ROBOT_STATE |
      C::ROBOT_STATE_ATTACHED_OBJECTS | C::WORLD_OBJECT_GEOMETRY | C::OCTOMAP |
      C::TRANSFORMS | C::ALLOWED_COLLISION_MATRIX | C::LINK_PADDING_AND_SCALING;
  auto future = scene_read_cli_->async_send_request(request);
  if (future.wait_for(std::chrono::milliseconds(750)) != std::future_status::ready) {
    scene_read_cli_->remove_pending_request(future);
    throw std::runtime_error("ready scene response timeout");
  }
  auto scene = future.get()->scene;
  if (scene.world.collision_objects.empty() || scene.is_diff ||
      !scene.world.octomap.octomap.data.empty() ||
      !scene.robot_state.attached_collision_objects.empty())
    throw std::runtime_error("ready scene incomplete or unsupported attachments");
  return scene;
}

static bool cad88_observed_bounds(const moveit::core::RobotState &state) {
  const auto *model = state.getRobotModel().get();
  const auto *group = model->getJointModelGroup("ur_manipulator");
  if (!group || group->getVariableCount() != 6 || !state.hasVelocities() ||
      !state.satisfiesBounds(group)) return false;
  size_t wheels = 0;
  for (const auto *j : model->getActiveJointModels()) {
    if (!state.satisfiesPositionBounds(j)) return false;
    const auto *v = state.getJointVelocities(j);
    for (size_t i=0; i<j->getVariableCount(); ++i) {
      if (!std::isfinite(v[i]) || !std::isfinite(state.getJointPositions(j)[i])) return false;
    }
    const auto &n=j->getName();
    if (n=="front_left_wheel_joint" || n=="front_right_wheel_joint" ||
        n=="rear_left_wheel_joint" || n=="rear_right_wheel_joint") {
      ++wheels;
      if (j->getType()!=moveit::core::JointModel::REVOLUTE || j->getVariableCount()!=1 ||
          std::fabs(v[0])*0.168*2. > 1.e-5) return false;
      const auto &lim=j->getVariableBounds().front();
      if (!lim.position_bounded_ && !lim.velocity_bounded_ &&
          lim.min_velocity_==0. && lim.max_velocity_==0.) continue;
    }
    if (!state.satisfiesVelocityBounds(j)) return false;
  }
  return wheels==4;
}

moveit::core::RobotStatePtr UR5eGripper::ready_observed_state() {
  if (!scene_sync_safe_.load() || !state_fresh() || !state_stopped() ||
      execution_cancel_pending_.load()) throw std::runtime_error("ready state not fresh/stopped/synchronized");
  {
    std::lock_guard<std::mutex> lock(motion_mutex_);
    if (ownership_.owner() != motion_control::Owner::idle)
      throw std::runtime_error("ready motion ownership busy");
  }
  sensor_msgs::msg::JointState::SharedPtr joints;
  { std::lock_guard<std::mutex> lock(local_state_mutex_); joints=local_joint_state_; }
  auto state=std::make_shared<moveit::core::RobotState>(move_group_->getRobotModel());
  state->setToDefaultValues();
  if (!joints || !moveit::core::jointStateToRobotState(*joints,*state) || !update_floating_root(*state))
    throw std::runtime_error("ready complete observed state unavailable");
  state->update();
  const char *cad88 = std::getenv("VISUAL_SERVOING_CAD88_PASSIVE");
  const bool passive = cad88 && std::string(cad88)=="1" && world_frame_planning_ &&
                       get_parameter("use_sim_time").as_bool();
  if (passive) {
    static const char *const wheels[] = {"front_left_wheel_joint","front_right_wheel_joint",
                                        "rear_left_wheel_joint","rear_right_wheel_joint"};
    if (joints->name.size()!=joints->position.size() || joints->velocity.size()!=joints->name.size())
      throw std::runtime_error("CAD88 incomplete joint feedback");
    for (const auto *wheel:wheels)
      if (std::count(joints->name.begin(),joints->name.end(),wheel)!=1)
        throw std::runtime_error("CAD88 missing or duplicate wheel feedback");
    if (!cad88_observed_bounds(*state)) throw std::runtime_error("CAD88 joint bounds or wheel rest not confirmed");
  } else if (!state->satisfiesBounds()) throw std::runtime_error("ready observed state outside bounds");
  return state;
}

bool UR5eGripper::ready_plan_still_current(std::string &reason) {
  try {
    if (scene_sync_generation_ != ready_scene_generation_ ||
        std::chrono::steady_clock::now()-ready_planned_at_ > std::chrono::seconds(5))
      throw std::runtime_error("ready scene generation changed or plan expired");
    auto state=ready_observed_state();std::vector<double> q;
    state->copyJointGroupPositions(PLANNING_GROUP,q);
    if(q.size()!=ready_start_q_.size()) throw std::runtime_error("ready start dimension changed");
    for(size_t i=0;i<q.size();++i)
      if(std::fabs(q[i]-ready_start_q_[i])>.01) throw std::runtime_error("ready arm start drifted");
    const auto root=state->getGlobalLinkTransform("base_link");
    if((root.translation()-ready_start_root_.translation()).norm()>.005 ||
       Eigen::Quaterniond(root.rotation()).angularDistance(Eigen::Quaterniond(ready_start_root_.rotation()))>.01)
      throw std::runtime_error("ready root drifted");
    const auto scene=read_ready_scene();
    if(scene.world!=ready_scene_snapshot_.world ||
       scene.allowed_collision_matrix!=ready_scene_snapshot_.allowed_collision_matrix ||
       scene.link_padding!=ready_scene_snapshot_.link_padding || scene.link_scale!=ready_scene_snapshot_.link_scale ||
       scene.fixed_frame_transforms!=ready_scene_snapshot_.fixed_frame_transforms)
      throw std::runtime_error("ready collision scene changed");
    return true;
  }catch(const std::exception &e){reason=e.what();return false;}
}

void UR5eGripper::plan_ready_return_cb(
    const std_srvs::srv::Trigger::Request::SharedPtr,
    std_srvs::srv::Trigger::Response::SharedPtr response) {
  has_last_plan_=false;ready_return_plan_=false;response->success=false;
  const auto planner=move_group_->getPlannerId();const double budget=move_group_->getPlanningTime();
  const auto begun=std::chrono::steady_clock::now();
  try {
    if(!ready_return_enabled_ || !get_parameter("use_sim_time").as_bool())
      throw std::runtime_error("ready return candidate disabled");
    auto state=ready_observed_state();const auto model=state->getRobotModel();
    const auto group=model->getJointModelGroup(PLANNING_GROUP);
    if(!group || group->getVariableCount()!=6) throw std::runtime_error("ready group mismatch");
    std::vector<double> current;state->copyJointGroupPositions(group,current);
    std::vector<double> goal{0.,-1.5707,0.,0.,-1.5707,0.};
    for(size_t i=0;i<goal.size();++i){
      const auto &bounds=model->getVariableBounds(group->getVariableNames()[i]);
      if(!bounds.position_bounded_ || !tcp_hcr_joint_branch::nearest_bounded_equivalent(
          current[i],goal[i],std::max(-6.2,bounds.min_position_),std::min(6.2,bounds.max_position_),goal[i]))
        throw std::runtime_error("ready equivalent target outside bounds");
    }
    ready_scene_snapshot_=read_ready_scene();ready_scene_generation_=scene_sync_generation_;
    planning_scene::PlanningScene scene(model);
    if(!scene.setPlanningSceneMsg(ready_scene_snapshot_) || !scene.isStateValid(*state,PLANNING_GROUP))
      throw std::runtime_error("ready start collision or invalid scene");
    move_group_->clearPoseTargets();move_group_->setStartState(*state);
    auto goal_state=*state;goal_state.setJointGroupPositions(group,goal);goal_state.update();
    if(!move_group_->setJointValueTarget(goal_state)) throw std::runtime_error("ready target rejected");
    auto parameters=move_group_->getPlannerParams("RRTConnectkConfigDefault",PLANNING_GROUP);
    parameters["type"]="geometric::RRTConnect";
    parameters["longest_valid_segment_fraction"]="0.0005";
    move_group_->setPlannerParams("ReadyReturnRRTConnect",PLANNING_GROUP,parameters,true);
    move_group_->setPlannerId("ReadyReturnRRTConnect");move_group_->setPlanningTime(5.);
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    if(move_group_->plan(plan)!=moveit::core::MoveItErrorCode::SUCCESS)
      throw std::runtime_error("ready RRTConnect planning failed");
    robot_trajectory::RobotTrajectory trajectory(model,PLANNING_GROUP);
    trajectory.setRobotTrajectoryMsg(*state,plan.trajectory_);
    trajectory_processing::IterativeParabolicTimeParameterization timing;
    if(!timing.computeTimeStamps(trajectory,.30,.30)) throw std::runtime_error("ready timing failed");
    trajectory.getRobotTrajectoryMsg(plan.trajectory_);
    const auto &jt=plan.trajectory_.joint_trajectory;
    if(jt.points.size()<2 || jt.joint_names!=group->getVariableNames() ||
       !plan.trajectory_.multi_dof_joint_trajectory.points.empty()) throw std::runtime_error("ready trajectory shape mismatch");
    auto previous=current;double previous_time=-1.;size_t samples=0;
    for(const auto &point:jt.points){
      double t=point.time_from_start.sec+point.time_from_start.nanosec*1e-9;
      if(point.positions.size()!=6 || !std::isfinite(t) || t<=previous_time || t<0. ||
         point.velocities.size()!=6 || point.accelerations.size()!=6)
        throw std::runtime_error("ready invalid timed trajectory");
      double largest=0.;
      for(size_t i=0;i<6;++i){
        const auto &limits=model->getVariableBounds(jt.joint_names[i]);
        if(!std::isfinite(point.positions[i]) || !std::isfinite(point.velocities[i]) || !std::isfinite(point.accelerations[i]) ||
           (limits.velocity_bounded_ && std::fabs(point.velocities[i])>limits.max_velocity_+1e-6) ||
           (limits.acceleration_bounded_ && std::fabs(point.accelerations[i])>limits.max_acceleration_+1e-6))
          throw std::runtime_error("ready invalid state or motion limits");
        largest=std::max(largest,std::fabs(point.positions[i]-previous[i]));
      }
      if(previous_time<0 && largest>.01) throw std::runtime_error("ready returned start mismatch");
      const int count=std::max(1,static_cast<int>(std::ceil(largest/.02)));
      for(int k=1;k<=count;++k){
        auto sample=*state;std::vector<double> q(6);
        for(size_t i=0;i<6;++i)q[i]=previous[i]+(point.positions[i]-previous[i])*k/count;
        sample.setJointGroupPositions(group,q);sample.update();++samples;
        if(!sample.satisfiesBounds(group) || !scene.isStateValid(sample,PLANNING_GROUP))
          throw std::runtime_error("ready interpolated path collision/bounds");
        if(std::chrono::steady_clock::now()-begun>std::chrono::seconds(9))
          throw std::runtime_error("ready verification deadline");
      }
      previous=point.positions;previous_time=t;
    }
    for(size_t i=0;i<6;++i)if(std::fabs(previous[i]-goal[i])>.01)throw std::runtime_error("ready endpoint mismatch");
    if(previous_time<=0.)throw std::runtime_error("ready zero duration");
    ready_start_q_=current;ready_start_root_=state->getGlobalLinkTransform("base_link");
    ready_planned_at_=std::chrono::steady_clock::now();std::string reason;
    if(!ready_plan_still_current(reason))throw std::runtime_error(reason);
    last_plan_=plan;has_last_plan_=true;ready_return_plan_=true;response->success=true;
    std::ostringstream out;out<<"{\"stage\":\"planned_only\",\"collision_samples\":"<<samples
      <<",\"waypoints\":"<<jt.points.size()<<",\"duration_s\":"<<previous_time<<",\"start_q\":[";
    for(size_t i=0;i<6;++i){out<<(i?",":"")<<current[i];}
    out<<"],\"goal_q\":[";
    for(size_t i=0;i<6;++i){out<<(i?",":"")<<goal[i];}
    out<<"]}";response->message=out.str();
  }catch(const std::exception &e){response->message=e.what();}
  move_group_->setStartStateToCurrentState();move_group_->clearPoseTargets();
  move_group_->setPlannerId(planner);move_group_->setPlanningTime(budget);
  RCLCPP_INFO(get_logger(),"READY_RETURN_PLAN success=%s %s",response->success?"true":"false",response->message.c_str());
}
