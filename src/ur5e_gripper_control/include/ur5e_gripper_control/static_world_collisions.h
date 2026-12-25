#pragma once

#include "ur5e_gripper_control/box_tiling.h"
#include <Eigen/Geometry>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <rclcpp/rclcpp.hpp>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace motion_control {
inline void apply_static_world(rclcpp::Node &node,
    moveit::planning_interface::PlanningSceneInterface &scene,
    std::vector<moveit_msgs::msg::CollisionObject> *canonical_world = nullptr) {
  for (const std::string key : {"environment_box_ids", "environment_plane_ids"})
    if (!node.has_parameter(key)) node.declare_parameter<std::vector<std::string>>(key, std::vector<std::string>{});
  for (const std::string key : {"environment_boxes", "environment_planes"})
    if (!node.has_parameter(key)) node.declare_parameter<std::vector<double>>(key, std::vector<double>{});
  const auto box_ids = node.get_parameter("environment_box_ids").as_string_array();
  const auto plane_ids = node.get_parameter("environment_plane_ids").as_string_array();
  const auto boxes = node.get_parameter("environment_boxes").as_double_array();
  const auto planes = node.get_parameter("environment_planes").as_double_array();
  if (boxes.size() != box_ids.size()*10 || planes.size() != plane_ids.size()*4 ||
      !std::all_of(boxes.begin(), boxes.end(), [](double v) { return std::isfinite(v); }) ||
      !std::all_of(planes.begin(), planes.end(), [](double v) { return std::isfinite(v); }))
    throw std::runtime_error("invalid static world collision parameter dimensions");
  std::vector<moveit_msgs::msg::CollisionObject> objects;
  std::set<std::string> identifiers;
  auto object = [&](const std::string &id) {
    if (id.empty() || !identifiers.insert(id).second) throw std::runtime_error("duplicate/empty static world ID");
    moveit_msgs::msg::CollisionObject result;
    result.header.frame_id = "world";
    result.id = id;
    result.operation = moveit_msgs::msg::CollisionObject::ADD;
    return result;
  };
  for (std::size_t i = 0; i < box_ids.size(); ++i) {
    const auto offset = i*10;
    auto item = object(box_ids[i]);
    geometry_msgs::msg::Pose pose;
    pose.position.x = boxes[offset]; pose.position.y = boxes[offset+1]; pose.position.z = boxes[offset+2];
    pose.orientation.x = boxes[offset+3]; pose.orientation.y = boxes[offset+4];
    pose.orientation.z = boxes[offset+5]; pose.orientation.w = boxes[offset+6];
    double norm = 0.;
    for (std::size_t j = 3; j < 7; ++j) norm += boxes[offset+j]*boxes[offset+j];
    if (std::abs(norm-1.) > 1e-6) throw std::runtime_error("static world box quaternion is not normalized");
    shape_msgs::msg::SolidPrimitive shape;
    shape.type = shape.BOX;
    for (std::size_t j = 7; j < 10; ++j) {
      if (boxes[offset+j] <= 0.) throw std::runtime_error("nonpositive static world box");
      shape.dimensions.push_back(boxes[offset+j]);
    }
    if (box_ids[i].rfind("static_world/ground_plane/", 0) == 0) {
      const Eigen::Quaterniond rotation(pose.orientation.w, pose.orientation.x,
                                        pose.orientation.y, pose.orientation.z);
      // The union is the same solid, with its original ID/pose/top surface.
      // Smaller AABBs avoid slab-induced broadphase degeneration after tilt.
      for (const auto &tile : box_tiles({shape.dimensions[0], shape.dimensions[1], shape.dimensions[2]}, 5.)) {
        auto tile_shape = shape;
        tile_shape.dimensions.assign(tile.size.begin(), tile.size.end());
        auto tile_pose = pose;
        const auto offset = (rotation*Eigen::Vector3d(tile.center[0], tile.center[1], tile.center[2])).eval();
        tile_pose.position.x += offset.x();
        tile_pose.position.y += offset.y();
        tile_pose.position.z += offset.z();
        item.primitives.push_back(tile_shape);
        item.primitive_poses.push_back(tile_pose);
      }
    } else {
      item.primitives.push_back(shape);
      item.primitive_poses.push_back(pose);
    }
    objects.push_back(item);
  }
  for (std::size_t i = 0; i < plane_ids.size(); ++i) {
    auto item = object(plane_ids[i]);
    shape_msgs::msg::Plane plane;
    double norm = 0.;
    for (std::size_t j = 0; j < 4; ++j) {
      plane.coef[j] = planes[i*4+j];
      if (j < 3) norm += plane.coef[j]*plane.coef[j];
    }
    if (std::abs(norm-1.) > 1e-6) throw std::runtime_error("invalid static world plane normal");
    geometry_msgs::msg::Pose pose;
    pose.orientation.w = 1.;
    item.planes.push_back(plane);
    item.plane_poses.push_back(pose);
    objects.push_back(item);
  }
  if (!objects.empty() && !scene.applyCollisionObjects(objects))
    throw std::runtime_error("static world collision synchronization failed; motion services withheld");
  if (canonical_world != nullptr)
    canonical_world->insert(canonical_world->end(), objects.begin(), objects.end());
  RCLCPP_INFO(node.get_logger(), "STATIC_WORLD_COLLISIONS boxes=%zu planes=%zu applied before motion services",
              box_ids.size(), plane_ids.size());
  std::size_t primitives = 0;
  for (const auto &item : objects) primitives += item.primitives.size();
  RCLCPP_INFO(node.get_logger(), "STATIC_WORLD_PRIMITIVES count=%zu ground_tile_size_m=5", primitives);
}
}
