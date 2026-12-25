import copy
import math
import os

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from ur_moveit_config.launch_common import load_yaml

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution

def apply_collision_resolution_fix(config, enabled):
    """Opt-in correction of the existing group setting's misplaced YAML key."""
    if not enabled:
        return config
    result = copy.deepcopy(config)
    key = 'longest_valid_segment_fraction'
    planners = result['planner_configs']
    value = planners[key]
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError('collision resolution must be a finite fraction between zero and one')
    group = result['ur_manipulator']
    if key in group and group[key] != value:
        raise ValueError('conflicting existing planning-group collision resolution')
    group[key] = planners.pop(key)
    return result

def launch_setup(context, *args, **kwargs):

    description_package = LaunchConfiguration("description_package")
    description_file = LaunchConfiguration("description_file")
    moveit_config_package = LaunchConfiguration("moveit_config_package")
    moveit_joint_limits_file = LaunchConfiguration("moveit_joint_limits_file")
    moveit_config_file = LaunchConfiguration("moveit_config_file")
    prefix = LaunchConfiguration("prefix")
    use_sim_time = LaunchConfiguration("use_sim_time")
    world_frame_planning = LaunchConfiguration("world_frame_planning")

    robot_description_content = Command(
        [
            PathJoinSubstitution([FindExecutable(name="xacro")]),
            " ",
            PathJoinSubstitution([FindPackageShare(description_package), "urdf", description_file]),

            " camera_model:=",
            LaunchConfiguration("camera_model"),
        ]
    )

    robot_description = {
        "robot_description": ParameterValue(robot_description_content, value_type=str)
    }

    robot_description_semantic_content = Command(
        [
            PathJoinSubstitution([FindExecutable(name="xacro")]),
            " ",
            PathJoinSubstitution(
                [FindPackageShare(moveit_config_package), "srdf", moveit_config_file]
            ),
            " camera_model:=",
            LaunchConfiguration("camera_model"),
            " world_frame_planning:=",
            world_frame_planning,
        ]
    )
    robot_description_semantic = {
        "robot_description_semantic": ParameterValue(
            robot_description_semantic_content, value_type=str)
    }

    robot_description_kinematics = PathJoinSubstitution(
        [FindPackageShare(moveit_config_package), "config", "kinematics.yaml"]
    )

    robot_description_planning = {
        "robot_description_planning": load_yaml(
            str(moveit_config_package.perform(context)),
            os.path.join("config", str(moveit_joint_limits_file.perform(context))),
        )
    }

    ompl_planning_pipeline_config = {
        "move_group": {
            "planning_plugin": "ompl_interface/OMPLPlanner",
            "request_adapters": """default_planner_request_adapters/AddTimeOptimalParameterization default_planner_request_adapters/FixWorkspaceBounds default_planner_request_adapters/FixStartStateBounds default_planner_request_adapters/FixStartStateCollision default_planner_request_adapters/FixStartStatePathConstraints""",
            "start_state_max_bounds_error": 0.1,
        }
    }
    ompl_planning_yaml = load_yaml("ur5e_gripper_moveit_config", "config/ompl_planning.yaml")
    ompl_planning_yaml = apply_collision_resolution_fix(
        ompl_planning_yaml,
        os.environ.get('VISUAL_SERVOING_OMPL_RESOLUTION_FIX') == '1')
    ompl_planning_pipeline_config["move_group"].update(ompl_planning_yaml)

    controllers_yaml = load_yaml("ur5e_gripper_moveit_config", "config/moveit_controllers.yaml")
    
    moveit_controllers = {
        "moveit_simple_controller_manager": controllers_yaml,
        "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "trajectory_execution" : {
            "allowed_execution_duration_scaling": 40.0,
            "allowed_goal_duration_margin": 5.0,
            "allowed_start_tolerance": 0.1,
        }
    }

    trajectory_execution = {
        "moveit_manage_controllers": False,
        "trajectory_execution.allowed_execution_duration_scaling": 40.0,
        "trajectory_execution.allowed_goal_duration_margin": 5.0,
        "trajectory_execution.allowed_start_tolerance": 0.1,
    }

    planning_scene_monitor_parameters = {
        "publish_planning_scene": True,
        "publish_geometry_updates": True,
        "publish_state_updates": True,
        "publish_transforms_updates": True,
        "publish_robot_description":True,
        "publish_robot_description_semantic":True,
    }

    occupancy = {
        "octomap_resolution": 0.1,
        "sensors": ["explicit_scene"],
        "explicit_scene.sensor_plugin": "~occupancy_map_monitor/PointCloudOctomapUpdater",
    }
    if LaunchConfiguration("occupancy_source", default="explicit").perform(context) == "zed_cloud_probe":
        if (LaunchConfiguration("camera_model").perform(context) != "zed_x" or
                os.environ.get("VISUAL_SERVOING_CAD88_PASSIVE") == "1"):
            raise ValueError("Point cloud probe requires isolated ZED X MoveIt without a patrol")
        from ament_index_python.resources import get_resources, get_resource
        from pathlib import Path
        index = "moveit_ros_occupancy_map_monitor__pluginlib__plugin"
        available = False
        for key in get_resources(index):
            entries, prefix_path = get_resource(index, key)
            for entry in entries.splitlines():
                xml = Path(prefix_path) / entry
                if xml.is_file() and "occupancy_map_monitor/PointCloudOctomapUpdater" in xml.read_text():
                    available = True
        if not available:
            raise RuntimeError("PointCloudOctomapUpdater not installed in this ROS prefix")
        occupancy = load_yaml("ur5e_gripper_moveit_config", "config/sensors_3d.yaml")
        occupancy["allow_trajectory_execution"] = False
    trace_library = os.environ.get('VISUAL_SERVOING_SCENE_RPC_TRACE_LIBRARY', '')
    trace_environment = {}
    if trace_library:
        if (not os.path.isabs(trace_library) or not os.path.isfile(trace_library) or
                any(c.isspace() or c == ':' for c in trace_library)):
            raise ValueError('scene RPC trace requires one existing absolute library path')
        previous_preload = os.environ.get('LD_PRELOAD', '')
        trace_environment['LD_PRELOAD'] = trace_library + (
            ':' + previous_preload if previous_preload else '')

    move_group_node = Node(
        package="moveit_ros_move_group",
        executable=os.environ.get("VISUAL_SERVOING_MOVE_GROUP_EXECUTABLE", "move_group"),
        output="screen",
        additional_env=trace_environment,
        parameters=[
            robot_description,
            robot_description_semantic,
            robot_description_kinematics,
            robot_description_planning,
            ompl_planning_pipeline_config,
            trajectory_execution,
            moveit_controllers,
            planning_scene_monitor_parameters,
            {"use_sim_time": use_sim_time},
            occupancy,
        ],
    )

    nodes_to_start = [
        move_group_node, 

    ]

    return nodes_to_start

def generate_launch_description():
    declared_arguments = [
        DeclareLaunchArgument("occupancy_source", default_value="explicit",
                              choices=["explicit", "zed_cloud_probe"],
                              description="Fixed objects or isolated ZED X map diagnostics without execution.")
    ]

    declared_arguments.append(
        DeclareLaunchArgument(
            "description_package",
            default_value="ur5e_gripper_moveit_config",
            description="Description package with robot URDF/XACRO files. Usually the argument \
        is not set, it enables use of a custom description.",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "description_file",
            default_value="ur5e_gripper.urdf.xacro",
            description="URDF/XACRO description file with the robot.",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "moveit_config_package",
            default_value="ur5e_gripper_moveit_config",
            description="MoveIt config package with robot SRDF/XACRO files. Usually the argument \
        is not set, it enables use of a custom moveit config.",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "moveit_config_file",
            default_value="ur5e_gripper.srdf.xacro",
            description="MoveIt SRDF/XACRO description file with the robot.",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "moveit_joint_limits_file",
            default_value="joint_limits.yaml",
            description="MoveIt joint limits that augment or override the values from the URDF robot_description.",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="true",
            description="Make MoveIt to use simulation time. This is needed for the trajectory planing in simulation.",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "prefix",
            default_value='""',
            description="Prefix of the joint names, useful for \
        multi-robot setup. If changed than also joint names in the controllers' configuration \
        have to be updated.",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument("launch_rviz", default_value="true", description="Launch RViz?")
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "camera_model",
            default_value="zed_x", choices=["zed_x", "d435"],
            description="相机型号：zed_x（默认）/ d435（回退档，论文复现）。",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "world_frame_planning",
            default_value="false",
            choices=["false", "true"],
            description="Opt in to MoveIt's floating world->base_footprint virtual joint.",
        )
    )

    return LaunchDescription(declared_arguments + [OpaqueFunction(function=launch_setup)])
