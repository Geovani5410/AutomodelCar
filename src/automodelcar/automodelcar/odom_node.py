#!/usr/bin/env python3
"""
odom_node.py  —  AutoModelCar · ROS2 Humble
============================================
Calcula la odometría del robot fusionando:
  - /imu     (sensor_msgs/Imu)     — ángulo yaw del MPU6050 via ESP32
  - /encoder/ticks (std_msgs/Int32) — pulsos del encoder del motor

Publica:
  /odom  (nav_msgs/Odometry)   — posición y velocidad en frame 'odom'

El modelo cinemático es un vehículo Ackermann (bicicleta):
  x_new  = x + Δd · cos(θ)
  y_new  = y + Δd · sin(θ)
  θ      = yaw del IMU (más confiable que integrar encoder)

Parámetros:
  wheel_radius_m     (float) — radio de la rueda en metros
  encoder_cpr        (int)   — pulsos por revolución del encoder
  wheelbase_m        (float) — distancia entre ejes en metros
  imu_yaw_offset_deg (float) — offset de calibración del MPU6050
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Imu
from std_msgs.msg import Int32
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

import numpy as np


def euler_from_quaternion(x, y, z, w):
    """Convierte cuaternión a roll, pitch, yaw."""
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2 * (w * y - z * x)
    pitch = math.asin(max(-1, min(1, sinp)))

    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def yaw_to_quaternion(yaw):
    """Convierte yaw a cuaternión (roll=pitch=0)."""
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    return 0.0, 0.0, sy, cy   # x, y, z, w


class OdomNode(Node):

    def __init__(self):
        super().__init__('odom_node')

        # ── Parámetros ─────────────────────────────────────────────────
        self.declare_parameter('wheel_radius_m',     0.3165)  # ~3.3 cm (ajustar)
        self.declare_parameter('encoder_cpr',        20)     # pulsos/rev (ajustar)
        self.declare_parameter('wheelbase_m',        0.251)  # distancia entre ejes (ajustar)
        self.declare_parameter('imu_yaw_offset_deg', 0.0)    # offset IMU

        self.r_wheel  = self.get_parameter('wheel_radius_m').value
        self.cpr      = self.get_parameter('encoder_cpr').value
        self.wb       = self.get_parameter('wheelbase_m').value
        yaw_off_deg   = self.get_parameter('imu_yaw_offset_deg').value
        self.yaw_off  = math.radians(yaw_off_deg)

        # ── Estado odometría ───────────────────────────────────────────
        self.x   = 0.0
        self.y   = 0.0
        self.yaw = 0.0        # del IMU

        self.last_ticks  = None
        self.last_stamp  = None
        self.linear_vel  = 0.0
        self.angular_vel = 0.0

        # ── QoS ────────────────────────────────────────────────────────
        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_re = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST, depth=10)

        # ── Subscripciones ─────────────────────────────────────────────
        self.sub_imu = self.create_subscription(
            Imu,   '/imu',            self.cb_imu,     qos_be)
        self.sub_enc = self.create_subscription(
            Int32, '/encoder/ticks',  self.cb_encoder, qos_re)

        # ── Publicaciones ──────────────────────────────────────────────
        self.pub_odom = self.create_publisher(Odometry, '/odom', qos_re)
        self.tf_bcast = TransformBroadcaster(self)

        self.get_logger().info('odom_node listo — esperando /imu y /encoder/ticks')

    # ──────────────────────────────────────────────────────────────────
    def cb_imu(self, msg: Imu):
        """Actualiza el yaw desde el MPU6050 (más estable que integrar encoder)."""
        q = msg.orientation
        _, _, yaw = euler_from_quaternion(q.x, q.y, q.z, q.w)
        self.yaw = yaw - self.yaw_off
        # Velocidad angular directa del giroscopio
        self.angular_vel = msg.angular_velocity.z

    # ──────────────────────────────────────────────────────────────────
    def cb_encoder(self, msg: Int32):
        """Integra el desplazamiento desde los pulsos del encoder."""
        now   = self.get_clock().now()
        ticks = msg.data

        if self.last_ticks is None:
            self.last_ticks = ticks
            self.last_stamp = now
            return

        delta_ticks = ticks - self.last_ticks
        dt = (now - self.last_stamp).nanoseconds * 1e-9

        if dt <= 0:
            return

        # Distancia recorrida en esta iteración
        delta_d = (delta_ticks / self.cpr) * (2.0 * math.pi * self.r_wheel)

        # Integrar posición usando el yaw del IMU
        self.x += delta_d * math.cos(self.yaw)
        self.y += delta_d * math.sin(self.yaw)

        self.linear_vel = delta_d / dt if dt > 0 else 0.0

        self.last_ticks = ticks
        self.last_stamp = now

        self._publish_odom(now)

    # ──────────────────────────────────────────────────────────────────
    def _publish_odom(self, stamp):
        qx, qy, qz, qw = yaw_to_quaternion(self.yaw)
        now_msg = stamp.to_msg()

        # ── Odometry message ───────────────────────────────────────────
        odom = Odometry()
        odom.header.stamp    = now_msg
        odom.header.frame_id = 'odom'
        odom.child_frame_id  = 'base_link'

        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw

        odom.twist.twist.linear.x  = self.linear_vel
        odom.twist.twist.angular.z = self.angular_vel

        self.pub_odom.publish(odom)

        # ── TF odom → base_link ────────────────────────────────────────
        tf = TransformStamped()
        tf.header.stamp       = now_msg
        tf.header.frame_id    = 'odom'
        tf.child_frame_id     = 'base_link'
        tf.transform.translation.x = self.x
        tf.transform.translation.y = self.y
        tf.transform.rotation.x = qx
        tf.transform.rotation.y = qy
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw
        self.tf_bcast.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    node = OdomNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()