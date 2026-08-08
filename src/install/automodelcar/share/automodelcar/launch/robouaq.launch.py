"""
robouaq.launch.py  —  RoboUAQ 2026
====================================
Lanza: camera + lane_detector + obstacle(visual) + sign_detector + odom + nav_controller

Regla 2.6: SOLO sensores de visión.
  → Sin VL53L0X
  → Obstáculos detectados por cámara
  → Señales via AprilTag 36h11

Uso:
  ros2 launch automodelcar robouaq.launch.py
  ros2 launch automodelcar robouaq.launch.py device_id:=2
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    cfg = os.path.join(
        get_package_share_directory('automodelcar'), 'config', 'robouaq.yaml')

    arg_device = DeclareLaunchArgument(
        'device_id', default_value='0',
        description='Índice de /dev/videoX')

    return LaunchDescription([
        arg_device,
        LogInfo(msg=['[RoboUAQ] Iniciando — device_id=',
                     LaunchConfiguration('device_id'),
                     ' | Solo sensores de visión (Regla 2.6)']),

        # ── Cámara ────────────────────────────────────────────────────
        Node(package='automodelcar', executable='camera_node',
             name='camera_node',
             parameters=[cfg, {'device_id': LaunchConfiguration('device_id')}],
             output='screen', emulate_tty=True),

        # ── Detección de carril ───────────────────────────────────────
        Node(package='automodelcar', executable='lane_detector_node',
             name='lane_detector_node',
             parameters=[cfg],
             output='screen', emulate_tty=True),

        # ── Detección de obstáculos (VISUAL — sin ToF) ────────────────
        Node(package='automodelcar', executable='obstacle_detector_node',
             name='obstacle_detector_node',
             parameters=[cfg],
             output='screen', emulate_tty=True),

        # ── Detección de señales AprilTag 36h11 ───────────────────────
        Node(package='automodelcar', executable='sign_detector_node',
             name='sign_detector_node',
             parameters=[cfg],
             output='screen', emulate_tty=True),

        # ── Odometría ─────────────────────────────────────────────────
        Node(package='automodelcar', executable='odom_node',
             name='odom_node',
             parameters=[cfg],
             output='screen', emulate_tty=True),

        # ── Controlador con lógica de intersección ────────────────────
        Node(package='automodelcar', executable='nav_controller_node',
             name='nav_controller_node',
             parameters=[cfg],
             output='screen', emulate_tty=True),
    ])