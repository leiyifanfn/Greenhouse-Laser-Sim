#pragma once

#include "ur5e_gripper_control/collision_scale.h"
#include "ur5e_gripper_control/threshold_collision_env.h"
#include <moveit/planning_scene/planning_scene.h>
#include <geometric_shapes/shapes.h>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace motion_control {
struct CollisionSample {
  bool self_collision = false, world_collision = false;
  double self_distance = std::numeric_limits<double>::max();
  double world_distance = std::numeric_limits<double>::max();
  double scale = 0., wall_s = 0.;
};

inline CollisionSample collision_sample(const planning_scene::PlanningScene &scene,
    const moveit::core::RobotState &state, const std::string &group,
    double self_threshold, double world_threshold, bool bounded) {
  if (scene.getCollisionDetectorName() != "FCL" ||
      !state.getRobotModel()->hasJointModelGroup(group) ||
      !std::isfinite(self_threshold) || self_threshold <= 0. ||
      !std::isfinite(world_threshold) || world_threshold <= 0.)
    throw std::invalid_argument("collision query requires FCL, a valid group and positive thresholds");
  if (bounded) {
    for (const auto &name : scene.getWorld()->getObjectIds()) {
      const auto object = scene.getWorld()->getObject(name);
      for (const auto &shape : object->shapes_)
        if (shape->type == shapes::PLANE)
          throw std::invalid_argument("FCL plane distance unsupported; retain a workspace-covering ground slab");
    }
  }
  const auto begin = std::chrono::steady_clock::now();
  CollisionSample sample;
  collision_detection::CollisionRequest check;
  check.group_name = group;
  check.distance = !bounded;
  check.contacts = true;
  const auto &acm = scene.getAllowedCollisionMatrix();
  for (bool self : {false, true}) {
    const auto env = self ? scene.getCollisionEnvUnpadded() : scene.getCollisionEnv();
    collision_detection::CollisionResult result;
    if (self) env->checkSelfCollision(check, result, state, acm);
    else env->checkRobotCollision(check, result, state, acm);
    double distance = result.distance;
    if (bounded && !result.collision) {
      collision_detection::DistanceRequest query;
      query.group_name = group;
      query.enableGroup(state.getRobotModel());
      query.acm = &acm;
      // GLOBAL overwrites distance_threshold in MoveIt 2.5.10's FCL callback.
      // SINGLE retains it and still returns the minimum over all checked pairs.
      query.type = collision_detection::DistanceRequestType::SINGLE;
      query.distance_threshold = self ? self_threshold : world_threshold;
      collision_detection::DistanceResult distances;
      const auto fcl = std::dynamic_pointer_cast<const collision_detection::CollisionEnvFCL>(env);
      if (!fcl) throw std::invalid_argument("unsupported collision environment");
      ThresholdCollisionEnv(*fcl).distance(query, distances, state, self);
      distance = distances.minimum_distance.distance;
    }
    if (self) {
      sample.self_collision = result.collision;
      sample.self_distance = distance;
    } else {
      sample.world_collision = result.collision;
      sample.world_distance = distance;
    }
  }
  sample.scale = collision_scale(sample.self_collision, sample.self_distance, self_threshold,
      sample.world_collision, sample.world_distance, world_threshold);
  sample.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
  return sample;
}
}
