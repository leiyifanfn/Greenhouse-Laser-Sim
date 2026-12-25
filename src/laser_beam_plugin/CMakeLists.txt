cmake_minimum_required(VERSION 3.8)
project(laser_beam_plugin)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(gazebo_ros REQUIRED)
find_package(gazebo_dev REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

add_library(laser_beam_plugin SHARED src/laser_beam_plugin.cpp)
ament_target_dependencies(
  laser_beam_plugin
  rclcpp
  gazebo_ros
  gazebo_dev
  std_msgs
  geometry_msgs
)
target_compile_features(laser_beam_plugin PUBLIC cxx_std_17)

add_executable(contact_observer src/contact_observer.cpp)
ament_target_dependencies(contact_observer gazebo_ros gazebo_dev)
target_compile_features(contact_observer PUBLIC cxx_std_17)
install(TARGETS contact_observer DESTINATION lib/${PROJECT_NAME})

ament_export_dependencies(
  ament_cmake
  rclcpp
  gazebo_ros
  gazebo_dev
  std_msgs
  geometry_msgs
)

install(TARGETS laser_beam_plugin
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

ament_package()
