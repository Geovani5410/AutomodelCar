#!/usr/bin/env python3
"""
obstacle_detector_node.py  —  AutoModelCar · ROS2 Humble
=========================================================
Fusiona dos fuentes de detección de obstáculos:
  1. Cámara (imagen RGB): detección visual por diferencia de color/contornos
  2. VL53L0X (sensor ToF via ESP32/micro-ROS): distancia directa en mm

Subscripciones:
  /camera/rgb/raw    (sensor_msgs/Image)
  /vl53/distance     (std_msgs/Float64)  — distancia en mm desde ESP32

Publicaciones:
  /obstacle/detected   (std_msgs/Bool)
  /obstacle/distance   (std_msgs/Float64)   — distancia al obstáculo más cercano [mm]
  /obstacle/debug      (sensor_msgs/Image)  — frame anotado
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import cv2
import numpy as np
from cv_bridge import CvBridge

from sensor_msgs.msg import Image
from std_msgs.msg import Float64, Bool


class ObstacleDetectorNode(Node):

    def __init__(self):
        super().__init__('obstacle_detector_node')

        # ── Parámetros ─────────────────────────────────────────────────
        self.declare_parameter('vl53_stop_mm',    300.0)  # distancia de parada [mm]
        self.declare_parameter('vl53_slow_mm',    600.0)  # distancia de frenado [mm]
        self.declare_parameter('cam_roi_ratio',    0.40)  # fracción superior del ROI
        self.declare_parameter('min_contour_area', 2000)  # área mínima obstáculo px²

        self.stop_mm   = self.get_parameter('vl53_stop_mm').value
        self.slow_mm   = self.get_parameter('vl53_slow_mm').value
        self.roi_ratio = self.get_parameter('cam_roi_ratio').value
        self.min_area  = self.get_parameter('min_contour_area').value

        # ── Estado interno ─────────────────────────────────────────────
        self.vl53_distance = float('inf')   # última lectura del ToF

        # ── QoS ────────────────────────────────────────────────────────
        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_re = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST, depth=5)

        # ── Subscripciones ─────────────────────────────────────────────
        self.sub_img  = self.create_subscription(
            Image,   '/camera/rgb/raw',  self.cb_image,  qos_be)
        self.sub_tof  = self.create_subscription(
            Float64, '/vl53/distance',   self.cb_vl53,   qos_re)

        # ── Publicaciones ──────────────────────────────────────────────
        self.pub_detected = self.create_publisher(Bool,    '/obstacle/detected',  qos_re)
        self.pub_distance = self.create_publisher(Float64, '/obstacle/distance',  qos_re)
        self.pub_debug    = self.create_publisher(Image,   '/obstacle/debug',     qos_be)

        self.bridge = CvBridge()
        self.get_logger().info('obstacle_detector_node listo')

    # ──────────────────────────────────────────────────────────────────
    def cb_vl53(self, msg: Float64):
        """Actualiza la distancia del sensor ToF."""
        self.vl53_distance = msg.data

    # ──────────────────────────────────────────────────────────────────
    def cb_image(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        h, w  = frame.shape[:2]
        debug = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # ── ROI: zona delantera del robot ──────────────────────────────
        roi_y = int(h * self.roi_ratio)

        # ── Detección visual de obstáculos ─────────────────────────────
        # Convertir a HSV para detectar objetos que contrastan con el piso
        hsv = cv2.cvtColor(frame[roi_y:], cv2.COLOR_RGB2HSV)

        # Máscara: objetos de colores distintos al piso (blanco/gris)
        # Ajustar estos rangos según el color del piso de la pista
        lower_obj = np.array([0,   50,  50])
        upper_obj = np.array([180, 255, 255])
        mask = cv2.inRange(hsv, lower_obj, upper_obj)

        # Morfología para limpiar ruido
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        cam_obstacle = False
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > self.min_area:
                cam_obstacle = True
                x, y, cw, ch = cv2.boundingRect(cnt)
                cv2.rectangle(debug, (x, y + roi_y), (x + cw, y + roi_y + ch),
                              (0, 0, 255), 2)

        # ── Fusión cámara + ToF ────────────────────────────────────────
        tof_obstacle = self.vl53_distance < self.slow_mm
        detected     = cam_obstacle or tof_obstacle

        # Distancia efectiva (ToF si está disponible, inf si no)
        effective_dist = self.vl53_distance

        self.pub_detected.publish(Bool(data=detected))
        self.pub_distance.publish(Float64(data=effective_dist))

        # ── Debug ──────────────────────────────────────────────────────
        color = (0, 0, 255) if detected else (0, 255, 0)
        cv2.line(debug, (0, roi_y), (w, roi_y), (80, 80, 80), 1)
        cv2.putText(debug,
                    f"ToF: {self.vl53_distance:.0f}mm  {'STOP' if tof_obstacle else 'OK'}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(debug,
                    f"CAM: {'OBSTÁCULO' if cam_obstacle else 'libre'}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        debug_msg = self.bridge.cv2_to_imgmsg(debug, encoding='bgr8')
        debug_msg.header = msg.header
        self.pub_debug.publish(debug_msg)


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