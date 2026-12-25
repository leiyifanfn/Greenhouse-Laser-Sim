#include "ur5e_gripper_control/ur5e_gripper.h"
#include "ur5e_gripper_control/scene_coordinates.h"
#include "ur5e_gripper_control/scene_root_gate.h"

#include <moveit/robot_state/robot_state.h>
#include <moveit/robot_state/conversions.h>
#include <moveit_msgs/msg/planning_scene_components.hpp>
#include <algorithm>
#include <future>
#include <map>
#include <set>
#include <stdexcept>
#include <cstdlib>
#include <thread>

namespace {
using Object = moveit_msgs::msg::CollisionObject;
namespace coordinates = motion_control::scene_coordinates;

template <class Service>
typename Service::Response::SharedPtr bounded_call(
    const typename rclcpp::Client<Service>::SharedPtr &client,
    const typename Service::Request::SharedPtr &request) {
  if (!client->service_is_ready()) throw std::runtime_error("scene RPC unavailable");
  auto future = client->async_send_request(request);
  if (future.wait_for(std::chrono::seconds(8)) != std::future_status::ready) {
    client->remove_pending_request(future.request_id);
    throw std::runtime_error("scene RPC timed out; late response cannot authorize motion");
  }
  auto response = future.get();
  if (!response) throw std::runtime_error("scene RPC returned no response");
  return response;
}

std::map<std::string, const Object *> indexed(const std::vector<Object> &objects) {
  std::map<std::string, const Object *> result;
  for (const auto &object : objects)
    if (!coordinates::valid_collision_object(object) ||
        !result.emplace(object.id, &object).second)
      throw std::runtime_error("invalid or duplicate scene object: " + object.id);
  return result;
}
}

void UR5eGripper::initialize_scene_sync() {
  const char *enabled = std::getenv("VISUAL_SERVOING_SCENE_COORDINATE_SYNC");
  const char *world_enabled = std::getenv("VISUAL_SERVOING_WORLD_FRAME_PLANNING");
  if (!has_parameter("world_frame_planning"))
    declare_parameter<bool>("world_frame_planning",world_enabled && std::string(world_enabled)=="1");
  world_frame_planning_ = get_parameter("world_frame_planning").as_bool();
  if (!has_parameter("scene_coordinate_sync_required"))
    declare_parameter<bool>("scene_coordinate_sync_required", enabled && std::string(enabled)=="1");
  scene_sync_safe_.store(!world_frame_planning_ && !get_parameter("scene_coordinate_sync_required").as_bool());
  scene_rpc_group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
  scene_read_cli_ = create_client<moveit_msgs::srv::GetPlanningScene>(
      "/get_planning_scene", rmw_qos_profile_services_default, scene_rpc_group_);
  scene_apply_cli_ = create_client<moveit_msgs::srv::ApplyPlanningScene>(
      "/apply_planning_scene", rmw_qos_profile_services_default, scene_rpc_group_);
  scene_sync_srv_ = create_service<ur5e_gripper_control::srv::SyncCollisionWorld>(
      "sync_collision_world", std::bind(&UR5eGripper::sync_collision_world_cb, this,
                                        std::placeholders::_1, std::placeholders::_2));
  scene_invalidate_srv_ = create_service<std_srvs::srv::Trigger>(
      "invalidate_scene_coordinates", [this](const std_srvs::srv::Trigger::Request::SharedPtr,
                                              std_srvs::srv::Trigger::Response::SharedPtr response) {
        scene_sync_safe_.store(false); scene_sync_faulted_ = true; has_last_plan_ = false;
        response->success = true; response->message = "scene coordinate fault latched; restart required";
      });
}

bool UR5eGripper::update_floating_root(moveit::core::RobotState &state) {
  if (!world_frame_planning_) return true;
  const auto *joint = state.getRobotModel()->getRootJoint();
  if (state.getRobotModel()->getModelFrame() != "world" ||
      joint->getType() != moveit::core::JointModel::FLOATING ||
      joint->getChildLinkModel()->getName() != "base_footprint") return false;
  const auto transform = tf_buffer_->lookupTransform("world",joint->getChildLinkModel()->getName(),tf2::TimePointZero);
  const auto age = (now()-rclcpp::Time(transform.header.stamp,get_clock()->get_clock_type())).seconds();
  if (age < -.01 || age > .1) return false;
  geometry_msgs::msg::Pose pose;
  pose.position.x=transform.transform.translation.x;
  pose.position.y=transform.transform.translation.y;
  pose.position.z=transform.transform.translation.z;
  pose.orientation=transform.transform.rotation;
  state.setJointPositions(joint,joint->getChildLinkModel()->getJointOriginTransform().inverse() *
                                  coordinates::poseMatrix(pose));
  state.update();
  return true;
}

void UR5eGripper::sync_collision_world_cb(
    const ur5e_gripper_control::srv::SyncCollisionWorld::Request::SharedPtr request,
    ur5e_gripper_control::srv::SyncCollisionWorld::Response::SharedPtr response) {
  const auto started = std::chrono::steady_clock::now();
  response->success = false;
  try {
    if (scene_sync_faulted_) throw std::runtime_error("scene synchronization fault latched; restart required");
    if (request->expected_generation != scene_sync_generation_)
      throw std::runtime_error("scene generation does not match caller");
    if (!state_fresh() || !state_stopped()) throw std::runtime_error("scene synchronization requires fresh stopped state");
    {
      std::lock_guard<std::mutex> lock(motion_mutex_);
      if (ownership_.owner() != motion_control::Owner::idle)
        throw std::runtime_error("scene synchronization requires idle motion owner");
    }
    scene_sync_safe_.store(false); has_last_plan_ = false;
    RCLCPP_INFO(get_logger(), "SCENE_SYNC_STAGE validate_snapshot");
    const auto &snapshot = request->world_from_base;
    const auto age = (now() - rclcpp::Time(snapshot.header.stamp, get_clock()->get_clock_type())).seconds();
    if (snapshot.header.frame_id != "world" || snapshot.child_frame_id != "base_link" ||
        age < -.01 || age > .5)
      throw std::runtime_error("world/base snapshot frame or age invalid");
    geometry_msgs::msg::Pose base_pose;
    base_pose.position.x = snapshot.transform.translation.x;
    base_pose.position.y = snapshot.transform.translation.y;
    base_pose.position.z = snapshot.transform.translation.z;
    base_pose.orientation = snapshot.transform.rotation;
    const auto world_from_base = coordinates::poseMatrix(base_pose);
    const auto &bq = base_pose.orientation;
    if (std::abs(bq.x*bq.x+bq.y*bq.y+bq.z*bq.z+bq.w*bq.w-1.) > 1e-6)
      throw std::runtime_error("world/base snapshot quaternion is not normalized");
    const auto model = move_group_->getRobotModel();
    const auto frame = move_group_->getPlanningFrame();
    const auto *link = model->getLinkModel("base_link");
    const bool world_frame = world_frame_planning_ && frame == "world";
    if (!link || (!world_frame && !model->getLinkModel(frame)) ||
        (world_frame_planning_ && !world_frame)) throw std::runtime_error("unexpected planning/base frame");
    if (world_frame && (model->getRootJoint()->getType()!=moveit::core::JointModel::FLOATING ||
        model->getJointModelGroup(PLANNING_GROUP)->getVariableCount()!=6))
      throw std::runtime_error("world model must retain floating root and six-joint arm group");
    for (auto *cursor = link; !world_frame && cursor && cursor->getName() != frame; ) {
      const auto *joint = cursor->getParentJointModel();
      if (!joint || joint->getType() != moveit::core::JointModel::FIXED)
        throw std::runtime_error("planning frame is not a fixed ancestor of base_link");
      cursor = joint->getParentLinkModel();
      if (!cursor) throw std::runtime_error("planning frame is not an ancestor of base_link");
    }
    moveit::core::RobotState state(model);
    state.setToDefaultValues(); state.update();
    Eigen::Isometry3d planning_from_world = Eigen::Isometry3d::Identity();
    if (!world_frame) {
      const Eigen::Isometry3d planning_from_base =
          state.getGlobalLinkTransform(frame).inverse() * state.getGlobalLinkTransform("base_link");
      planning_from_world = planning_from_base * world_from_base.inverse();
    }

    auto canonical = canonical_world_;
    indexed(canonical);
    std::set<std::string> source_ids;
    for (const auto &object : canonical) source_ids.insert(object.id);
    const auto box_ids = get_parameter("environment_box_ids").as_string_array();
    const auto plane_ids = get_parameter("environment_plane_ids").as_string_array();
    for (const auto &id : box_ids)
      if (!source_ids.count(id)) throw std::runtime_error("missing canonical environment object: " + id);
    for (const auto &id : plane_ids)
      if (!source_ids.count(id)) throw std::runtime_error("missing canonical plane: " + id);
    if (!source_ids.count("soil_ground")) throw std::runtime_error("canonical ground unavailable");
    if (get_parameter("plant_leaf_collision").as_bool()) {
      const auto count = get_parameter("plant_leaf_poses").as_double_array().size()/4;
      if (!count) throw std::runtime_error("canonical leaf configuration empty");
      for (std::size_t i=0; i<count; ++i) {
        const auto id = i == 0 ? "plant14_leaf" : "station_leaf_" + std::to_string(i);
        if (!source_ids.count(id)) throw std::runtime_error("missing canonical leaf: " + id);
      }
    }
    const auto proxies = indexed(request->proxies);
    for (const auto &[id, object] : proxies) {
      if (object->header.frame_id != "world" ||
          (id != "soil_ground" && id.rfind("plant_",0) != 0 && id.rfind("scene_box_",0) != 0))
        throw std::runtime_error("unexpected patrol proxy: " + id);
      if (source_ids.count(id) && id != "soil_ground")
        throw std::runtime_error("proxy attempts to replace canonical object: " + id);
    }
    if (proxies.count("soil_ground"))
      canonical.erase(std::remove_if(canonical.begin(),canonical.end(),
                                    [](const Object &o){return o.id=="soil_ground";}),canonical.end());
    canonical.insert(canonical.end(), request->proxies.begin(), request->proxies.end());
    std::vector<Object> expected;
    for (const auto &object : canonical) {
      if (object.header.frame_id != "world") throw std::runtime_error("canonical source is not world frame");
      expected.push_back(coordinates::transformed(object, planning_from_world, frame));
    }
    const auto expected_by_id = indexed(expected);
    RCLCPP_INFO(get_logger(), "SCENE_SYNC_STAGE read_before objects=%zu",expected.size());
    auto read_request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    using Components = moveit_msgs::msg::PlanningSceneComponents;
    read_request->components.components = Components::WORLD_OBJECT_GEOMETRY |
        Components::OCTOMAP | Components::ROBOT_STATE_ATTACHED_OBJECTS;
    auto before = bounded_call<moveit_msgs::srv::GetPlanningScene>(scene_read_cli_, read_request)->scene;
    if (!before.world.octomap.octomap.data.empty() || !before.robot_state.attached_collision_objects.empty())
      throw std::runtime_error("unexpected octomap or attached objects; not transformed");
    const auto actual = indexed(before.world.collision_objects);
    for (const auto &[id, object] : actual)
      if (!expected_by_id.count(id)) throw std::runtime_error("unknown backend object preserved; synchronization refused: " + id);
    if (!scene_sync_expected_.empty()) {
      auto previous = scene_sync_expected_;
      previous.erase(std::remove_if(previous.begin(),previous.end(),[&](const Object &o) {
        return !actual.count(o.id) && proxies.count(o.id);
      }),previous.end());
      if (!coordinates::equivalent(previous,before.world.collision_objects))
        throw std::runtime_error("backend changed since previous verified generation");
    }
    for (const auto &object : canonical_world_)
      if (!actual.count(object.id) && !proxies.count(object.id))
        throw std::runtime_error("canonical backend object missing: " + object.id);

    auto apply = std::make_shared<moveit_msgs::srv::ApplyPlanningScene::Request>();
    apply->scene.is_diff = true;
    for (const auto &object : expected) {
      if (actual.count(object.id) && coordinates::same_geometry(object, *actual.at(object.id))) {
        const auto &stored = *actual.at(object.id);
        if (world_frame && coordinates::equivalent({object},{stored})) continue;
        const auto first_pose = [](const Object &o) -> const geometry_msgs::msg::Pose & {
          if (!o.primitive_poses.empty()) return o.primitive_poses.front();
          if (!o.mesh_poses.empty()) return o.mesh_poses.front();
          return o.plane_poses.front();
        };
        const auto root = coordinates::poseMessage(coordinates::poseMatrix(object.pose,true) *
            coordinates::poseMatrix(first_pose(object)) *
            coordinates::poseMatrix(first_pose(stored)).inverse());
        if (!coordinates::same_effective_poses(object.pose,object.primitive_poses,root,stored.primitive_poses) ||
            !coordinates::same_effective_poses(object.pose,object.mesh_poses,root,stored.mesh_poses) ||
            !coordinates::same_effective_poses(object.pose,object.plane_poses,root,stored.plane_poses))
          throw std::runtime_error("backend local poses differ non-rigidly: " + object.id);
        Object move;
        move.id = object.id; move.header = object.header; move.pose = root;
        move.operation = Object::MOVE;
        apply->scene.world.collision_objects.push_back(std::move(move));
        ++response->moved_objects;
      } else {
        if (actual.count(object.id) && object.id != "soil_ground")
          throw std::runtime_error("existing geometry mismatch: " + object.id);
        auto added = object; added.operation = Object::ADD;
        apply->scene.world.collision_objects.push_back(std::move(added));
        ++response->added_objects;
      }
    }
    RCLCPP_INFO(get_logger(), "SCENE_SYNC_STAGE apply");
    apply->scene.robot_state.is_diff = true;
    if (!apply->scene.world.collision_objects.empty() &&
        !bounded_call<moveit_msgs::srv::ApplyPlanningScene>(scene_apply_cli_, apply)->success)
      throw std::runtime_error("scene application rejected");
    RCLCPP_INFO(get_logger(), "SCENE_SYNC_STAGE read_after");
    auto after = bounded_call<moveit_msgs::srv::GetPlanningScene>(scene_read_cli_, read_request)->scene;
    if (!after.world.octomap.octomap.data.empty() || !after.robot_state.attached_collision_objects.empty() ||
        !coordinates::equivalent(expected, after.world.collision_objects))
      throw std::runtime_error("scene geometry/ID/effective-pose readback mismatch");
    if (!state_fresh() || !state_stopped()) throw std::runtime_error("motion changed during scene synchronization");
    if (world_frame) {
      auto current_request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
      current_request->components.components = Components::ROBOT_STATE;
      geometry_msgs::msg::TransformStamped verified_base;
      std::size_t samples = 0;
      const auto sample_root = [&]() -> coordinates::RootCheckSample {
        const auto current = bounded_call<moveit_msgs::srv::GetPlanningScene>(scene_read_cli_,current_request)->scene.robot_state;
        const auto &names = current.multi_dof_joint_state.joint_names;
        if (std::find(names.begin(),names.end(),model->getRootJoint()->getName())==names.end())
          throw std::runtime_error("backend floating root state missing");
        moveit::core::RobotState backend(model);
        backend.setToDefaultValues();
        moveit::core::robotStateMsgToRobotState(current,backend);
        backend.update();
        const auto latest = tf_buffer_->lookupTransform("world","base_link",tf2::TimePointZero);
        const auto latest_age = (now()-rclcpp::Time(latest.header.stamp,get_clock()->get_clock_type())).seconds();
        geometry_msgs::msg::Pose pose;
        pose.position.x=latest.transform.translation.x; pose.position.y=latest.transform.translation.y;
        pose.position.z=latest.transform.translation.z; pose.orientation=latest.transform.rotation;
        const auto actual_base = coordinates::poseMatrix(pose);
        const auto &backend_base = backend.getGlobalLinkTransform("base_link");
        const auto delta = (backend_base.translation()-actual_base.translation()).norm();
        const auto angle = (backend_base.rotation()-actual_base.rotation()).norm();
        RCLCPP_INFO(get_logger(),"WORLD_ROOT_CHECK age=%.6f translation=%.9f rotation=%.9f",latest_age,delta,angle);
        verified_base = latest;
        ++samples;
        return {latest_age,delta,angle};
      };
      const auto steady_seconds = [] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
      };
      const bool verified = coordinates::wait_root_verified(sample_root,steady_seconds,
          [] { std::this_thread::sleep_for(std::chrono::milliseconds(10)); },8.);
      RCLCPP_INFO(get_logger(),"WORLD_ROOT_GATE samples=%zu verified=%s",samples,verified ? "true" : "false");
      if (!verified)
        throw std::runtime_error("backend root/TF mismatch or stale root");
      if (!state_fresh() || !state_stopped())
        throw std::runtime_error("motion changed while waiting for fresh world root");
      response->world_from_base = verified_base;
    } else {
    const auto latest = tf_buffer_->lookupTransform("world","base_link",tf2::TimePointZero);
    const auto latest_age = (now()-rclcpp::Time(latest.header.stamp,get_clock()->get_clock_type())).seconds();
    geometry_msgs::msg::Pose latest_pose;
    latest_pose.position.x=latest.transform.translation.x;
    latest_pose.position.y=latest.transform.translation.y;
    latest_pose.position.z=latest.transform.translation.z;
    latest_pose.orientation=latest.transform.rotation;
    const auto world_from_latest = coordinates::poseMatrix(latest_pose);
    const double base_delta = (world_from_latest.translation()-world_from_base.translation()).norm();
    const double rotation_delta = (world_from_latest.rotation()-world_from_base.rotation()).norm();
    RCLCPP_INFO(get_logger(), "SCENE_SYNC_BASE_CHECK age=%.6f translation=%.9f rotation=%.9f",
                latest_age,base_delta,rotation_delta);
    if (latest_age < -.01 || latest_age > .1 ||
        base_delta > 1e-4 || rotation_delta > 1e-4)
      throw std::runtime_error("base moved or TF became stale during scene synchronization");
    response->world_from_base = snapshot;
    }
    scene_sync_expected_ = std::move(expected);
    response->object_count = scene_sync_expected_.size();
    response->generation = ++scene_sync_generation_;
    response->planning_frame = frame;
    scene_sync_safe_.store(true); response->success = true;
    response->message = "complete world geometry and effective poses verified";
  } catch (const std::exception &error) {
    if (!scene_sync_safe_.load()) scene_sync_faulted_ = true;
    response->message = error.what();
    RCLCPP_ERROR(get_logger(), "SCENE_SYNC rejected: %s", error.what());
  }
  response->elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
  RCLCPP_INFO(get_logger(), "SCENE_SYNC success=%d generation=%lu objects=%u elapsed=%.6f %s",
              response->success, response->generation, response->object_count,
              response->elapsed_s, response->message.c_str());
}
