#!/usr/bin/env python3
"""
lane_detector_node.py  —  AutoModelCar · ROS2 Humble
=====================================================
Detecta las líneas del carril usando Canny + Hough.
Publica el error lateral (píxeles desde el centro) para
que nav_controller lo use en el PID de dirección.

Subscripciones:
  /camera/rgb/raw   (sensor_msgs/Image)

Publicaciones:
  /lane/error       (std_msgs/Float64)   — error lateral en px (+der, -izq)
  /lane/detected    (std_msgs/Bool)      — True si se ve carril
  /lane/debug       (sensor_msgs/Image)  — frame anotado para rqt
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import cv2
import numpy as np
from cv_bridge import CvBridge

from sensor_msgs.msg import Image
from std_msgs.msg import Float64, Bool


class LaneDetectorNode(Node):

    def __init__(self):
        super().__init__('lane_detector_node')

        # ── Parámetros tuneables ───────────────────────────────────────
        self.declare_parameter('roi_top_ratio',   0.55)  # fracción superior ignorada
        self.declare_parameter('canny_low',        50)
        self.declare_parameter('canny_high',       150)
        self.declare_parameter('hough_threshold',  30)
        self.declare_parameter('hough_min_length', 20)
        self.declare_parameter('hough_max_gap',    40)
        self.declare_parameter('blur_kernel',       5)

        self.roi_ratio    = self.get_parameter('roi_top_ratio').value
        self.canny_low    = self.get_parameter('canny_low').value
        self.canny_high   = self.get_parameter('canny_high').value
        self.h_thresh     = self.get_parameter('hough_threshold').value
        self.h_min_len    = self.get_parameter('hough_min_length').value
        self.h_max_gap    = self.get_parameter('hough_max_gap').value
        self.blur_k       = self.get_parameter('blur_kernel').value

        # ── QoS ────────────────────────────────────────────────────────
        qos_sub = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_pub = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST, depth=5)

        # ── Subscripciones ─────────────────────────────────────────────
        self.sub = self.create_subscription(
            Image, '/camera/rgb/raw', self.cb_image, qos_sub)

        # ── Publicaciones ──────────────────────────────────────────────
        self.pub_error    = self.create_publisher(Float64, '/lane/error',    qos_pub)
        self.pub_detected = self.create_publisher(Bool,    '/lane/detected', qos_pub)
        self.pub_debug    = self.create_publisher(Image,   '/lane/debug',    qos_pub)

        self.bridge = CvBridge()
        self.get_logger().info('lane_detector_node listo')

    # ──────────────────────────────────────────────────────────────────
    def cb_image(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        h, w  = frame.shape[:2]

        # ── Preprocesamiento ───────────────────────────────────────────
        gray    = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (self.blur_k, self.blur_k), 0)
        edges   = cv2.Canny(blurred, self.canny_low, self.canny_high)

        # ── ROI: solo la parte inferior de la imagen ───────────────────
        roi_y = int(h * self.roi_ratio)
        mask  = np.zeros_like(edges)
        mask[roi_y:, :] = 255
        edges_roi = cv2.bitwise_and(edges, mask)

        # ── Transformada de Hough ──────────────────────────────────────
        lines = cv2.HoughLinesP(
            edges_roi,
            rho=1, theta=np.pi / 180,
            threshold=self.h_thresh,
            minLineLength=self.h_min_len,
            maxLineGap=self.h_max_gap
        )

        debug = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.line(debug, (0, roi_y), (w, roi_y), (100, 100, 100), 1)  # ROI boundary

        left_pts  = []
        right_pts = []
        cx_img    = w / 2.0

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)

                # Filtrar líneas casi horizontales
                if abs(slope) < 0.3:
                    continue

                # Clasificar en izquierda / derecha por posición y pendiente
                mid_x = (x1 + x2) / 2.0
                if slope < 0 and mid_x < cx_img:      # izquierda
                    left_pts.append((x1, y1, x2, y2))
                    cv2.line(debug, (x1, y1), (x2, y2), (0, 200, 0), 2)
                elif slope > 0 and mid_x > cx_img:    # derecha
                    right_pts.append((x1, y1, x2, y2))
                    cv2.line(debug, (x1, y1), (x2, y2), (0, 0, 255), 2)

        # ── Calcular centro del carril ─────────────────────────────────
        lane_center, detected = self._lane_center(left_pts, right_pts, w, h)
        error = float(lane_center - cx_img)   # + → carril a la derecha del centro

        # ── Publicar ───────────────────────────────────────────────────
        self.pub_error.publish(Float64(data=error))
        self.pub_detected.publish(Bool(data=detected))

        # Debug: dibujar centro del carril
        cv2.circle(debug, (int(lane_center), h - 20), 6, (0, 255, 255), -1)
        cv2.circle(debug, (int(cx_img),      h - 20), 4, (255, 255, 0),  2)
        cv2.putText(debug, f'error: {error:.1f}px', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        debug_msg = self.bridge.cv2_to_imgmsg(debug, encoding='bgr8')
        debug_msg.header = msg.header
        self.pub_debug.publish(debug_msg)

    # ──────────────────────────────────────────────────────────────────
    def _lane_center(self, left, right, w, h):
        """
        Estima la posición X del centro del carril en el borde inferior.
        Usa regresión lineal si hay puntos suficientes.
        """
        ref_y = h - 10    # fila de referencia (fondo de imagen)

        def fit_x(pts):
            """Retorna la X interpolada en ref_y dado un conjunto de segmentos."""
            all_x, all_y = [], []
            for x1, y1, x2, y2 in pts:
                all_x += [x1, x2]
                all_y += [y1, y2]
            if len(all_x) < 2:
                return None
            coef = np.polyfit(all_y, all_x, 1)   # x = a·y + b
            return float(np.polyval(coef, ref_y))

        lx = fit_x(left)  if left  else None
        rx = fit_x(right) if right else None

        if lx is not None and rx is not None:
            return (lx + rx) / 2.0, True
        elif lx is not None:
            return lx + w * 0.25, True   # estimar: centro = línea izq + ¼ ancho
        elif rx is not None:
            return rx - w * 0.25, True
        else:
            return w / 2.0, False        # sin carril detectado → centro imagen


def main(args=None):
    rclpy.init(args=args)
    node = LaneDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()