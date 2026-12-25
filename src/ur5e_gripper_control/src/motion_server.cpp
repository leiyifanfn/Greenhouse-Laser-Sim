#include <memory>
#include <cstdio>
#include <rclcpp/rclcpp.hpp>

#include "ur5e_gripper_control/ur5e_gripper.h"

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::NodeOptions options;
  options.automatically_declare_parameters_from_overrides(true);
  auto node = std::make_shared<UR5eGripper>(options);
  node->init();

  RCLCPP_INFO(node->get_logger(),
              "motion_server ready. Registered services:\n"
              "  /ur5e_gripper/plan_to_pose  (ur5e_gripper_control/srv/PlanToPose)\n"
              "  /ur5e_gripper/execute_plan  (std_srvs/srv/Trigger)\n"
              "  /ur5e_gripper/go_ready      (std_srvs/srv/Trigger)\n"
              "  /ur5e_gripper/fire          (ur5e_gripper_control/srv/Fire)");

  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  executor.spin();
  executor.remove_node(node);
  std::weak_ptr<UR5eGripper> lifetime=node;
  node->shutdown_runtime();
  node.reset();
  if (!lifetime.expired()) {
    std::fprintf(stderr,"MOTION_SERVER_LIFETIME retained after explicit cleanup\n");
    rclcpp::shutdown();
    return 2;
  }
  std::fprintf(stderr,"MOTION_SERVER_LIFETIME released before static destruction\n");
  rclcpp::shutdown();
  return 0;
}
