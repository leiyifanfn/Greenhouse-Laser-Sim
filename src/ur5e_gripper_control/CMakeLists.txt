cmake_minimum_required(VERSION 3.8)
project(ur5e_gripper_control)

set(CMAKE_CXX_STANDARD 17)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)

  set_source_files_properties(src/scene_synchronization.cpp PROPERTIES COMPILE_OPTIONS "-O2")
endif()

include_directories(include)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(moveit_common REQUIRED)
find_package(moveit_core REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(moveit_ros_planning REQUIRED)
find_package(moveit_visual_tools REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(control_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(joint_trajectory_controller REQUIRED)
find_package(controller_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(realtime_tools REQUIRED)
add_library(terminal_safe_controller SHARED src/terminal_safe_controller.cpp)
ament_target_dependencies(terminal_safe_controller
  joint_trajectory_controller controller_interface pluginlib rclcpp rclcpp_action control_msgs realtime_tools)
pluginlib_export_plugin_description_file(controller_interface terminal_safe_controller_plugin.xml)
install(TARGETS terminal_safe_controller LIBRARY DESTINATION lib)

find_package(tf2 REQUIRED)
find_package(gazebo_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/PlanToPose.srv"
  "srv/PlanCartesianPath.srv"
  "srv/Fire.srv"
  "srv/StartJointTrajectory.srv"
  "srv/SyncCollisionWorld.srv"
  "msg/PestMeasure.msg"
  "msg/PestFireTarget.msg"
  DEPENDENCIES geometry_msgs trajectory_msgs moveit_msgs
)

rosidl_get_typesupport_target(cpp_typesupport_target
  ${PROJECT_NAME} "rosidl_typesupport_cpp")
add_executable(motion_server
  src/motion_server.cpp
  src/scene_synchronization.cpp
  src/ready_return.cpp
  src/ur5e_gripper.cpp)
ament_target_dependencies(motion_server
  rclcpp
  sensor_msgs
  ament_index_cpp
  rclcpp_action
  moveit_msgs
  moveit_core
  moveit_ros_planning_interface
  control_msgs
  std_msgs
  std_srvs
)
target_include_directories(motion_server PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(motion_server ${cpp_typesupport_target})
ament_target_dependencies(motion_server trajectory_msgs)
install(TARGETS motion_server
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
