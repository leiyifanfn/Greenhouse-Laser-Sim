

import os

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    mc_pkg = 'ur5e_gripper_moveit_config'

    sim_control = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare(mc_pkg), 'launch',
                                  'ur5e_gripper_sim_control.launch.py'])]),
        launch_arguments={'launch_rviz': 'false', 'gazebo_world_file': os.environ['GREENHOUSE_WORLD'], 'gui': os.environ.get('GREENHOUSE_GUI','true')}.items(),
    )

    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare(mc_pkg), 'launch',
                                  'ur5e_gripper_moveit.launch.py'])]),
        launch_arguments={'launch_rviz': 'false'}.items(),
    )

    motion_server = Node(
        package='ur5e_gripper_control', executable='motion_server',
        name='motion_server', output='screen',
        parameters=[{'use_sim_time': True}],
    )

    vision_params = PathJoinSubstitution(
        [FindPackageShare('vision'), 'config', 'start_laser.yaml'])
    obj_detect = Node(package='vision', executable='obj_detect',
                      name='obj_detect', output='screen',
                      parameters=[{'use_sim_time': True, 'view_image': os.environ.get('GREENHOUSE_GUI')=='true'}])
    det_tf = Node(package='vision', executable='det_tf',
                  name='det_tf', output='screen',
                  parameters=[{'use_sim_time': True}])
    pcp = Node(package='vision', executable='point_cloud_processor',
               name='point_cloud_processor', output='screen',
               parameters=[{'use_sim_time': True}])
    laser_kill = Node(package='vision', executable='laser_kill_node',
                      name='laser_kill_node', output='screen',
                      parameters=[vision_params, {'use_sim_time': True}])

    patrol_cfg = os.environ['GREENHOUSE_CONFIG']
    patrol = Node(package='patrol', executable='patrol_node',
                  name='patrol_node', output='screen',
                  parameters=[{'config_file': patrol_cfg,
                               'use_sim_time': True}])

    caterpillar = Node(
        package='vision', executable='caterpillar_move',
        name='caterpillar_move', output='screen',
        parameters=[{'use_sim_time': True,
                     'config_file':
                         patrol_cfg,
                     'stationary': os.environ.get('GREENHOUSE_MOVING','0') != '1',
                     'path_radius': 0.05,
                     'speed': 0.006,
                     'gait_freq': 0.6,
                     'arch_amp': 0.006,
                     'pitch_amp': 0.15,
                     'update_hz': 8.0}])

    return LaunchDescription([
        sim_control,
        TimerAction(period=10.0, actions=[moveit]),
        TimerAction(period=15.0, actions=[motion_server]),
        TimerAction(period=20.0, actions=[obj_detect, det_tf, pcp, laser_kill]),
        TimerAction(period=25.0, actions=[patrol]),
        *([TimerAction(period=28.0, actions=[caterpillar])] if os.environ.get('GREENHOUSE_MOVING')=='1' else []),
    ])
