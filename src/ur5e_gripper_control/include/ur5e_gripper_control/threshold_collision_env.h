#pragma once

#include <moveit/collision_detection_fcl/collision_env_fcl.h>
#include <moveit/collision_detection_fcl/collision_common.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace motion_control {
inline bool threshold_distance_callback(fcl::CollisionObjectd *a,
    fcl::CollisionObjectd *b, void *opaque, double &bound) {
  auto &data = *static_cast<collision_detection::DistanceData *>(opaque);
  if (data.done) return true;
  bound = std::min(data.req->distance_threshold, data.res->minimum_distance.distance)+1e-9;
  const double lower = a->getAABB().distance(b->getAABB());
  if (!std::isfinite(lower) || !std::isfinite(bound) || bound <= 0.)
    throw std::runtime_error("invalid conservative collision distance bound");
  // Exact padded FCL geometry is contained in these AABBs. No closer pair can
  // be discarded; retain boundary pairs despite floating-point roundoff.
  if (lower > bound) return data.done;
  const bool done = collision_detection::distanceCallback(a, b, opaque, bound);
  bound = std::min(data.req->distance_threshold, data.res->minimum_distance.distance)+1e-9;
  return done;
}

class ThresholdCollisionEnv : public collision_detection::CollisionEnvFCL {
public:
  explicit ThresholdCollisionEnv(const collision_detection::CollisionEnvFCL &source)
      : collision_detection::CollisionEnvFCL(source,
            std::make_shared<collision_detection::World>(*source.getWorld())) {}

  void distance(const collision_detection::DistanceRequest &request,
      collision_detection::DistanceResult &result,
      const moveit::core::RobotState &state, bool self) const {
    collision_detection::DistanceData data(&request, &result);
    if (self) {
      collision_detection::FCLManager manager;
      allocSelfCollisionBroadPhase(state, manager);
      manager.manager_->distance(&data, &threshold_distance_callback);
    } else {
      collision_detection::FCLObject robot;
      constructFCLObjectRobot(state, robot);
      for (const auto &object : robot.collision_objects_) {
        if (data.done) break;
        manager_->distance(object.get(), &data, &threshold_distance_callback);
      }
    }
  }
};
}
