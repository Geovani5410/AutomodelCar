"""
automodelcar.launch.py  —  AutoModelCar · ROS2 Humble
======================================================
Lanza todos los nodos del sistema.

Argumentos de CLI:
  device_id  — índice de /dev/videoX  (default: 0)
  mode       — 'auto' | 'manual'      (default: auto)

Ejemplos:
  ros2 launch automodelcar automodelcar.launch.py
  ros2 launch automodelcar automodelcar.launch.py device_id:=2
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():

    pkg   = get_package_share_directory('automodelcar')
    cfg   = os.path.join(pkg, 'config', 'automodelcar.yaml')

    # ── Argumentos ────────────────────────────────────────────────────
    arg_device = DeclareLaunchArgument(
        'device_id', default_value='0',
        description='Índice de /dev/videoX (0, 1, 2...)')

    arg_mode = DeclareLaunchArgument(
        'mode', default_value='auto',
        description='"auto" activa nav_controller | "manual" solo cámara+detectores')

    # ── camera_node ───────────────────────────────────────────────────
    camera_node = Node(
        package='automodelcar', executable='camera_node',
        name='camera_node',
        parameters=[cfg, {'device_id': LaunchConfiguration('device_id')}],
        output='screen', emulate_tty=True,
    )

    # ── lane_detector_node ────────────────────────────────────────────
    lane_node = Node(
        package='automodelcar', executable='lane_detector_node',
        name='lane_detector_node',
        parameters=[cfg],
        output='screen', emulate_tty=True,
    )

    # ── obstacle_detector_node ────────────────────────────────────────
    obstacle_node = Node(
        package='automodelcar', executable='obstacle_detector_node',
        name='obstacle_detector_node',
        parameters=[cfg],
        output='screen', emulate_tty=True,
    )

    # ── odom_node ─────────────────────────────────────────────────────
    odom_node = Node(
        package='automodelcar', executable='odom_node',
        name='odom_node',
        parameters=[cfg],
        output='screen', emulate_tty=True,
    )

    # ── nav_controller_node ───────────────────────────────────────────
    nav_node = Node(
        package='automodelcar', executable='nav_controller_node',
        name='nav_controller_node',
        parameters=[cfg],
        output='screen', emulate_tty=True,
    )

    return LaunchDescription([
        arg_device,
        arg_mode,
        LogInfo(msg=['AutoModelCar — iniciando con device_id=',
                     LaunchConfiguration('device_id'),
                     '  mode=', LaunchConfiguration('mode')]),
        camera_node,
        lane_node,
        obstacle_node,
        odom_node,
        nav_node,
    ])