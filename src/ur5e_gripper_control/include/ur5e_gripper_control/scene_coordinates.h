#pragma once

#include <Eigen/Geometry>
#include <geometry_msgs/msg/pose.hpp>
#include <moveit_msgs/msg/collision_object.hpp>

#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace motion_control::scene_coordinates {

// CollisionObject.pose was historically left at its all-zero message default.
// Treat that root pose as identity, but never apply that exception to a shape
// pose: a shape needs an actual, non-zero quaternion.
inline bool pose_to_isometry(const geometry_msgs::msg::Pose &pose,
                             Eigen::Isometry3d &result,
                             bool allow_default_root_pose = false) {
  const double values[] = {pose.position.x, pose.position.y, pose.position.z,
                           pose.orientation.x, pose.orientation.y,
                           pose.orientation.z, pose.orientation.w};
  for (const double value : values)
    if (!std::isfinite(value)) return false;

  const Eigen::Vector3d translation(pose.position.x, pose.position.y, pose.position.z);
  const Eigen::Quaterniond quaternion(pose.orientation.w, pose.orientation.x,
                                      pose.orientation.y, pose.orientation.z);
  const double squared_norm = quaternion.squaredNorm();
  if (squared_norm == 0.0) {
    if (!allow_default_root_pose) return false;
    result = Eigen::Isometry3d::Identity();
    result.translation() = translation;
    return true;
  }
  if (squared_norm < 1e-24) return false;

  result = Eigen::Isometry3d::Identity();
  result.translation() = translation;
  result.linear() = quaternion.normalized().toRotationMatrix();
  return true;
}

inline geometry_msgs::msg::Pose poseMessage(const Eigen::Isometry3d &transform) {
  if (!transform.matrix().array().isFinite().all())
    throw std::invalid_argument("collision-object transform is non-finite");
  geometry_msgs::msg::Pose result;
  result.position.x = transform.translation().x();
  result.position.y = transform.translation().y();
  result.position.z = transform.translation().z();
  const Eigen::Quaterniond quaternion(transform.rotation());
  result.orientation.x = quaternion.x();
  result.orientation.y = quaternion.y();
  result.orientation.z = quaternion.z();
  result.orientation.w = quaternion.w();
  return result;
}

inline Eigen::Isometry3d poseMatrix(const geometry_msgs::msg::Pose &pose,
                                    bool allow_default = false) {
  Eigen::Isometry3d result;
  if (!pose_to_isometry(pose, result, allow_default))
    throw std::invalid_argument("collision-object pose is invalid");
  return result;
}

inline bool finite_transform(const Eigen::Isometry3d &transform) {
  return transform.matrix().array().isFinite().all();
}

inline bool valid_shape_poses(const std::vector<geometry_msgs::msg::Pose> &poses) {
  for (const auto &pose : poses) {
    Eigen::Isometry3d ignored;
    if (!pose_to_isometry(pose, ignored)) return false;
  }
  return true;
}

inline bool valid_geometry(const moveit_msgs::msg::CollisionObject &object) {
  for (const auto &primitive : object.primitives) {
    if (primitive.dimensions.empty()) return false;
    for (const double dimension : primitive.dimensions)
      if (!std::isfinite(dimension) || dimension <= 0.0) return false;
  }
  for (const auto &mesh : object.meshes) {
    if (mesh.vertices.empty() || mesh.triangles.empty()) return false;
    for (const auto &vertex : mesh.vertices)
      if (!std::isfinite(vertex.x) || !std::isfinite(vertex.y) || !std::isfinite(vertex.z))
        return false;
    for (const auto &triangle : mesh.triangles)
      for (const auto index : triangle.vertex_indices)
        if (index >= mesh.vertices.size()) return false;
  }
  for (const auto &plane : object.planes) {
    double normal_squared_norm = 0.0;
    for (std::size_t i = 0; i < plane.coef.size(); ++i) {
      if (!std::isfinite(plane.coef[i])) return false;
      if (i < 3) normal_squared_norm += plane.coef[i] * plane.coef[i];
    }
    if (normal_squared_norm < 1e-24) return false;
  }
  return true;
}

inline bool valid_subframes(const moveit_msgs::msg::CollisionObject &object) {
  if (object.subframe_names.size() != object.subframe_poses.size()) return false;
  std::map<std::string, bool> names;
  for (std::size_t i = 0; i < object.subframe_names.size(); ++i) {
    if (object.subframe_names[i].empty() || !names.emplace(object.subframe_names[i], true).second)
      return false;
    Eigen::Isometry3d ignored;
    if (!pose_to_isometry(object.subframe_poses[i], ignored)) return false;
  }
  return true;
}

inline bool valid_collision_object(const moveit_msgs::msg::CollisionObject &object) {
  Eigen::Isometry3d root;
  if (object.id.empty() || object.header.frame_id.empty() ||
      !pose_to_isometry(object.pose, root, true)) return false;
  if (object.primitives.size() != object.primitive_poses.size() ||
      object.meshes.size() != object.mesh_poses.size() ||
      object.planes.size() != object.plane_poses.size())
    return false;
  if (object.primitives.empty() && object.meshes.empty() && object.planes.empty()) return false;
  return valid_geometry(object) && valid_subframes(object) &&
         valid_shape_poses(object.primitive_poses) && valid_shape_poses(object.mesh_poses) &&
         valid_shape_poses(object.plane_poses);
}

inline moveit_msgs::msg::CollisionObject transformed(
    moveit_msgs::msg::CollisionObject source,
    const Eigen::Isometry3d &target_from_world,
    std::string frame) {
  if (frame.empty() || !finite_transform(target_from_world) || !valid_collision_object(source))
    throw std::invalid_argument("collision object or target transform is invalid");
  source.header.frame_id = std::move(frame);
  // Local shape poses deliberately stay unchanged: only the object root moves.
  source.pose = poseMessage(target_from_world * poseMatrix(source.pose, true));
  return source;
}

inline bool same_primitive(const shape_msgs::msg::SolidPrimitive &left,
                           const shape_msgs::msg::SolidPrimitive &right) {
  return left.type == right.type && left.dimensions == right.dimensions;
}

inline bool same_mesh(const shape_msgs::msg::Mesh &left, const shape_msgs::msg::Mesh &right) {
  if (left.vertices.size() != right.vertices.size() ||
      left.triangles.size() != right.triangles.size())
    return false;
  for (std::size_t i = 0; i < left.vertices.size(); ++i) {
    const auto &a = left.vertices[i];
    const auto &b = right.vertices[i];
    if (a.x != b.x || a.y != b.y || a.z != b.z) return false;
  }
  for (std::size_t i = 0; i < left.triangles.size(); ++i)
    if (left.triangles[i].vertex_indices != right.triangles[i].vertex_indices) return false;
  return true;
}

inline bool same_plane(const shape_msgs::msg::Plane &left, const shape_msgs::msg::Plane &right) {
  return left.coef == right.coef;
}

inline bool same_geometry(const moveit_msgs::msg::CollisionObject &left,
                          const moveit_msgs::msg::CollisionObject &right) {
  if (left.primitives.size() != right.primitives.size() ||
      left.meshes.size() != right.meshes.size() || left.planes.size() != right.planes.size())
    return false;
  for (std::size_t i = 0; i < left.primitives.size(); ++i)
    if (!same_primitive(left.primitives[i], right.primitives[i])) return false;
  for (std::size_t i = 0; i < left.meshes.size(); ++i)
    if (!same_mesh(left.meshes[i], right.meshes[i])) return false;
  for (std::size_t i = 0; i < left.planes.size(); ++i)
    if (!same_plane(left.planes[i], right.planes[i])) return false;
  return true;
}

inline bool same_effective_poses(const geometry_msgs::msg::Pose &left_root,
                                 const std::vector<geometry_msgs::msg::Pose> &left_shapes,
                                 const geometry_msgs::msg::Pose &right_root,
                                 const std::vector<geometry_msgs::msg::Pose> &right_shapes,
                                 double tolerance = 1e-7) {
  if (!std::isfinite(tolerance) || tolerance < 0.0 || left_shapes.size() != right_shapes.size())
    return false;
  Eigen::Isometry3d left_root_transform;
  Eigen::Isometry3d right_root_transform;
  if (!pose_to_isometry(left_root, left_root_transform, true) ||
      !pose_to_isometry(right_root, right_root_transform, true))
    return false;
  for (std::size_t i = 0; i < left_shapes.size(); ++i) {
    Eigen::Isometry3d left_shape;
    Eigen::Isometry3d right_shape;
    if (!pose_to_isometry(left_shapes[i], left_shape) ||
        !pose_to_isometry(right_shapes[i], right_shape) ||
        !(left_root_transform * left_shape).matrix().isApprox(
            (right_root_transform * right_shape).matrix(), tolerance))
      return false;
  }
  return true;
}

inline bool same_effective_subframes(const moveit_msgs::msg::CollisionObject &left,
                                     const moveit_msgs::msg::CollisionObject &right,
                                     double tolerance) {
  if (left.subframe_names.size() != right.subframe_names.size()) return false;
  std::map<std::string, const geometry_msgs::msg::Pose *> right_by_name;
  for (std::size_t i = 0; i < right.subframe_names.size(); ++i)
    if (!right_by_name.emplace(right.subframe_names[i], &right.subframe_poses[i]).second)
      return false;
  for (std::size_t i = 0; i < left.subframe_names.size(); ++i) {
    const auto right_it = right_by_name.find(left.subframe_names[i]);
    if (right_it == right_by_name.end() ||
        !same_effective_poses(left.pose, {left.subframe_poses[i]}, right.pose,
                              {*right_it->second}, tolerance))
      return false;
  }
  return true;
}

inline bool equivalent(
    const std::vector<moveit_msgs::msg::CollisionObject> &expected,
    const std::vector<moveit_msgs::msg::CollisionObject> &actual,
    double pose_tolerance = 1e-7) {
  if (expected.size() != actual.size()) return false;
  std::map<std::string, const moveit_msgs::msg::CollisionObject *> expected_by_id;
  std::map<std::string, const moveit_msgs::msg::CollisionObject *> actual_by_id;
  for (const auto &object : expected) {
    if (!valid_collision_object(object) || !expected_by_id.emplace(object.id, &object).second)
      return false;
  }
  for (const auto &object : actual) {
    if (!valid_collision_object(object) || !actual_by_id.emplace(object.id, &object).second)
      return false;
  }
  if (expected_by_id.size() != actual_by_id.size()) return false;
  for (const auto &[id, expected_object] : expected_by_id) {
    const auto actual_it = actual_by_id.find(id);
    if (actual_it == actual_by_id.end()) return false;
    const auto &actual_object = *actual_it->second;
    if (expected_object->header.frame_id != actual_object.header.frame_id ||
        !same_geometry(*expected_object, actual_object) ||
        !same_effective_poses(expected_object->pose, expected_object->primitive_poses,
                              actual_object.pose, actual_object.primitive_poses, pose_tolerance) ||
        !same_effective_poses(expected_object->pose, expected_object->mesh_poses,
                              actual_object.pose, actual_object.mesh_poses, pose_tolerance) ||
        !same_effective_poses(expected_object->pose, expected_object->plane_poses,
                              actual_object.pose, actual_object.plane_poses, pose_tolerance) ||
        !same_effective_subframes(*expected_object, actual_object, pose_tolerance))
      return false;
  }
  return true;
}

}  // namespace motion_control::scene_coordinates
