from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable
)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from ament_index_python.packages import get_package_share_directory, get_package_prefix
import os

def launch_setup(context, *args, **kwargs):

    description_package = LaunchConfiguration("description_package")
    description_file = LaunchConfiguration("description_file")
    launch_rviz = LaunchConfiguration("launch_rviz")
    gazebo_world_file = os.path.join(
        FindPackageShare(package='ur5e_gripper_moveit_config').find('ur5e_gripper_moveit_config'),
        'gazebo','sim_env.world'
    )

    world_override = LaunchConfiguration("gazebo_world_file").perform(context)
    if world_override:
        gazebo_world_file = world_override

    rviz_config_file = PathJoinSubstitution(
        [FindPackageShare(description_package), "rviz", "view_robot.rviz"]
    )

    robot_description_content = Command(
        [
            PathJoinSubstitution([FindExecutable(name="xacro")]),
            " ",
            PathJoinSubstitution(
                [FindPackageShare(description_package), "urdf", description_file]
            ),

            " camera_model:=",
            LaunchConfiguration("camera_model"),
            " simulation_controllers_file:=",
            LaunchConfiguration("simulation_controllers_file"),
            " initial_positions_file:=",
            LaunchConfiguration("initial_positions_file"),
        ]
    )

    robot_description = {
        "robot_description": ParameterValue(robot_description_content, value_type=str)
    }

    robot_state_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="both",
        parameters=[{"use_sim_time": True}, robot_description],
    )

    world_odom_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="world_to_odom",
        arguments=["0", "0", "0", "0", "0", "0", "world", "odom"],
        parameters=[{"use_sim_time": True}],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="log",
        arguments=["-d", rviz_config_file],
        condition=IfCondition(launch_rviz),
    )

    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager"],
    )

    delay_rviz_after_joint_state_broadcaster_spawner = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[rviz_node],
        )
    )

    ur5e_arm_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["ur5e_arm_controller", "-c", "/controller_manager"],
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [FindPackageShare("gazebo_ros"), "/launch", "/gazebo.launch.py"]
        ),
        launch_arguments={
            "world": gazebo_world_file,
            "params_file": LaunchConfiguration("gazebo_params_file"),
            "pause": "false",

            "gui": LaunchConfiguration("gui"),
        }.items(),
    )

    gazebo_spawn_robot = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        name="spawn_ur",
        arguments=[
            "-entity", "ur5e_gripper",
            "-topic", "robot_description",
            "-x", "5.65", "-y", "-3.0", "-z", "0.0",
            "-R", "0.0", "-P", "0.0", "-Y", "3.14159",
            "-timeout", "180.0",
        ],
        output="screen",
    )

    set_gazebo_resource_path = SetEnvironmentVariable(
        name="GAZEBO_RESOURCE_PATH",
        value=os.path.join(
            get_package_share_directory("ur5e_gripper_moveit_config"), "gazebo"
        ) + ":" + os.environ.get("GAZEBO_RESOURCE_PATH", "/usr/share/gazebo-11"),
    )

    set_gazebo_plugin_path = None
    try:
        _plugin_prefix = get_package_prefix("laser_beam_plugin")
        _plugin_lib = os.path.join(_plugin_prefix, "lib")
        _existing_pp = os.environ.get("GAZEBO_PLUGIN_PATH", "")
        set_gazebo_plugin_path = SetEnvironmentVariable(
            name="GAZEBO_PLUGIN_PATH",
            value=_plugin_lib if not _existing_pp else _plugin_lib + ":" + _existing_pp,
        )
    except Exception:
        set_gazebo_plugin_path = None

    nodes_to_start = [
        set_gazebo_resource_path,
        set_gazebo_plugin_path,
        robot_state_publisher_node,
        world_odom_tf,
        joint_state_broadcaster_spawner,
        delay_rviz_after_joint_state_broadcaster_spawner,
        ur5e_arm_controller_spawner,
        gazebo,
        gazebo_spawn_robot,
    ]

    return [n for n in nodes_to_start if n is not None]

def generate_launch_description():
    declared_arguments = []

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
            "prefix",
            default_value='""',
            description="Prefix of the joint names, useful for \
        multi-robot setup. If changed than also joint names in the controllers' configuration \
        have to be updated.",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "start_joint_controller",
            default_value="true",
            description="Enable headless mode for robot control",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "initial_joint_controller",
            default_value="ur5e_arm_controller",
            description="Robot controller to start.",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument("launch_rviz", default_value="False", description="Launch RViz?")
    )
    declared_arguments.append(DeclareLaunchArgument(
        "initial_positions_file", default_value=PathJoinSubstitution([
            FindPackageShare('ur5e_gripper_moveit_config'), 'config', 'initial_positions.yaml']),
        description="Initial simulation joints; original READY pose remains default."))
    declared_arguments.append(
        DeclareLaunchArgument(
            "gazebo_world_file",
            default_value="",
            description="Override Gazebo world file (absolute path); empty = sim_env.world.",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument("gazebo_params_file", default_value="",
                              description="Optional Gazebo ROS parameters; empty preserves defaults.")
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "simulation_controllers_file", default_value=os.environ.get(
                "VISUAL_SERVOING_SIMULATION_CONTROLLERS_FILE", "") or PathJoinSubstitution([
                    FindPackageShare("ur5e_gripper_moveit_config"), "config",
                    "ur5e_gripper_controllers.yaml"]),
            description="Optional controller adapter; original native JTC remains default.")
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
            "gui",
            default_value="true",
            description="Launch gzclient GUI? headless(false) 省 ~0.6GB 内存。",
        )
    )

    return LaunchDescription(declared_arguments + [OpaqueFunction(function=launch_setup)])
