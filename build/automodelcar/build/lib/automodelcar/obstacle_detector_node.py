#!/usr/bin/env python3
"""
obstacle_detector_node.py  —  AutoModelCar · ROS2 Humble
=========================================================
Dos modos según competencia (parámetro 'mode'):

  'tof'    — TMR: usa VL53L0X vía /vl53/distance
  'visual' — RoboUAQ: solo cámara (regla 2.6, sin sensores IR)
             Detecta banderas por color HSV en zona delantera

Publicaciones:
  /obstacle/detected  (std_msgs/Bool)
  /obstacle/distance  (std_msgs/Float64)  — mm (inf si no aplica)
  /obstacle/zone      (std_msgs/String)   — CLEAR | SLOW | STOP
  /obstacle/debug     (sensor_msgs/Image) — solo en modo visual
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Float64, Bool, String


class ObstacleDetectorNode(Node):

    def __init__(self):
        super().__init__('obstacle_detector_node')

        # ── Parámetros comunes ─────────────────────────────────────────
        self.declare_parameter('mode',       'tof')    # 'tof' | 'visual'

        # Parámetros modo ToF (TMR)
        self.declare_parameter('stop_mm',    300.0)
        self.declare_parameter('slow_mm',    600.0)
        self.declare_parameter('timeout_s',    0.5)

        # Parámetros modo visual (RoboUAQ) — banderas
        self.declare_parameter('flag_h_low',       5)
        self.declare_parameter('flag_h_high',      25)
        self.declare_parameter('flag_s_low',      120)
        self.declare_parameter('flag_v_low',       80)
        self.declare_parameter('min_contour_area', 1500)
        self.declare_parameter('stop_visual_area', 4000)
        self.declare_parameter('roi_top_ratio',    0.35)

        self.mode     = self.get_parameter('mode').value
        self.stop_mm  = self.get_parameter('stop_mm').value
        self.slow_mm  = self.get_parameter('slow_mm').value
        self.timeout  = self.get_parameter('timeout_s').value

        self.h_low    = self.get_parameter('flag_h_low').value
        self.h_high   = self.get_parameter('flag_h_high').value
        self.s_low    = self.get_parameter('flag_s_low').value
        self.v_low    = self.get_parameter('flag_v_low').value
        self.min_area = self.get_parameter('min_contour_area').value
        self.stop_area= self.get_parameter('stop_visual_area').value
        self.roi_ratio= self.get_parameter('roi_top_ratio').value

        # ── Estado ─────────────────────────────────────────────────────
        self.tof_distance = float('inf')
        self.tof_stamp    = self.get_clock().now()

        # ── QoS ────────────────────────────────────────────────────────
        qos_be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                            history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_re = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                            history=HistoryPolicy.KEEP_LAST, depth=5)

        # ── Publicaciones ──────────────────────────────────────────────
        self.pub_detected = self.create_publisher(Bool,    '/obstacle/detected', qos_re)
        self.pub_distance = self.create_publisher(Float64, '/obstacle/distance', qos_re)
        self.pub_zone     = self.create_publisher(String,  '/obstacle/zone',     qos_re)
        self.pub_debug    = self.create_publisher(Image,   '/obstacle/debug',    qos_be)

        self.bridge = CvBridge()

        if self.mode == 'tof':
            # Modo TMR: suscribir al ToF
            self.create_subscription(
                Float64, '/vl53/distance', self.cb_tof, qos_re)
            self.create_timer(0.1, self.publish_tof_state)
            self.get_logger().info(
                f'obstacle_detector [TMR/ToF] — '
                f'SLOW<{self.slow_mm:.0f}mm  STOP<{self.stop_mm:.0f}mm')

        elif self.mode == 'visual':
            # Modo RoboUAQ: suscribir a cámara
            self.create_subscription(
                Image, '/camera/rgb/raw', self.cb_image_visual, qos_be)
            self.get_logger().info(
                f'obstacle_detector [RoboUAQ/Visual] — '
                f'banderas HSV H:[{self.h_low}-{self.h_high}]')
        else:
            self.get_logger().error(f"Modo desconocido: '{self.mode}'. Usa 'tof' o 'visual'")

    # ── Modo ToF (TMR) ────────────────────────────────────────────────
    def cb_tof(self, msg: Float64):
        self.tof_distance = msg.data
        self.tof_stamp    = self.get_clock().now()

    def publish_tof_state(self):
        elapsed = (self.get_clock().now() - self.tof_stamp).nanoseconds * 1e-9
        dist = float('inf') if elapsed > self.timeout else self.tof_distance

        if dist < self.stop_mm:
            zone, detected = 'STOP',  True
        elif dist < self.slow_mm:
            zone, detected = 'SLOW',  True
        else:
            zone, detected = 'CLEAR', False

        self.pub_detected.publish(Bool(data=detected))
        self.pub_distance.publish(Float64(data=dist))
        self.pub_zone.publish(String(data=zone))

    # ── Modo Visual (RoboUAQ) ─────────────────────────────────────────
    def cb_image_visual(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        h, w  = frame.shape[:2]
        roi_y = int(h * self.roi_ratio)

        # Sólo analizar la zona delantera (ROI inferior)
        roi   = frame[roi_y:, :]
        hsv   = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)

        # Máscara de color de bandera
        mask = cv2.inRange(
            hsv,
            np.array([self.h_low,  self.s_low, self.v_low]),
            np.array([self.h_high, 255,        255])
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        max_area = 0.0
        debug = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.line(debug, (0, roi_y), (w, roi_y), (80, 80, 80), 1)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > self.min_area:
                max_area = max(max_area, area)
                x, y, cw, ch = cv2.boundingRect(cnt)
                cv2.rectangle(debug,
                              (x, y + roi_y), (x + cw, y + roi_y + ch),
                              (0, 0, 255), 2)

        # Clasificar zona por tamaño del contorno
        if max_area >= self.stop_area:
            zone, detected = 'STOP',  True
        elif max_area >= self.min_area:
            zone, detected = 'SLOW',  True
        else:
            zone, detected = 'CLEAR', False

        self.pub_detected.publish(Bool(data=detected))
        self.pub_distance.publish(Float64(data=float('inf')))  # sin ToF
        self.pub_zone.publish(String(data=zone))

        # Debug
        color = (0, 0, 255) if detected else (0, 200, 0)
        cv2.putText(debug, f'BANDERA: {zone}  area={max_area:.0f}px²',
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        dbg_msg = self.bridge.cv2_to_imgmsg(debug, encoding='bgr8')
        dbg_msg.header = msg.header
        self.pub_debug.publish(dbg_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()