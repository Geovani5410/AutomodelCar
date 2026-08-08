#!/usr/bin/env python3
"""
sign_detector_node.py  —  AutoModelCar · ROS2 Humble · RoboUAQ 2026
=====================================================================
Detecta AprilTags (familia 36h11) en /camera/rgb/raw y los mapea
a comandos de señal de tráfico según el reglamento RoboUAQ.

Reglamento 1.5:
  Marcadores AprilTags, family 36h11, tamaño 4-8 cm,
  con marco blanco de 1 cm colocados debajo de cada letrero.

Señales → Comandos:
  No pasar    → NO_ENTER
  Sin Salida  → NO_ENTER
  Vuelta der  → TURN_RIGHT
  Vuelta izq  → TURN_LEFT
  Siga frente → STRAIGHT
  Alto        → STOP  (punto de llegada)

Dependencia:
  pip install pupil-apriltags   (detección sin ROS extra)

Suscripciones:
  /camera/rgb/raw   (sensor_msgs/Image)

Publicaciones:
  /sign/cmd         (std_msgs/String)   — comando de señal
  /sign/detected    (std_msgs/Bool)
  /sign/tag_id      (std_msgs/Int32)    — ID del tag detectado
  /sign/debug       (sensor_msgs/Image) — frame anotado
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String, Bool, Int32

try:
    from pupil_apriltags import Detector
    APRILTAG_AVAILABLE = True
except ImportError:
    APRILTAG_AVAILABLE = False


# ── Mapa ID → comando (ajustar con IDs reales de la competencia) ──
# Los IDs los confirma el organizador o se pueden leer en la pista de prueba
DEFAULT_TAG_MAP = {
    0: 'NO_ENTER',    # No pasar
    1: 'NO_ENTER',    # Sin salida
    2: 'TURN_RIGHT',  # Vuelta a la derecha
    3: 'TURN_LEFT',   # Vuelta a la izquierda
    4: 'STRAIGHT',    # Siga de frente
    5: 'STOP',        # Alto — punto de llegada
}

CMD_COLORS = {
    'NO_ENTER':   (0,   0,   255),
    'TURN_RIGHT': (0,   200, 0),
    'TURN_LEFT':  (0,   200, 0),
    'STRAIGHT':   (0,   200, 0),
    'STOP':       (0,   0,   200),
    'GO':         (100, 100, 100),
}


class SignDetectorNode(Node):

    def __init__(self):
        super().__init__('sign_detector_node')

        if not APRILTAG_AVAILABLE:
            self.get_logger().error(
                'pupil-apriltags no instalado. '
                'Ejecuta: pip install pupil-apriltags --break-system-packages')

        # ── Parámetros ─────────────────────────────────────────────────
        self.declare_parameter('apriltag_family',  '36h11')
        self.declare_parameter('tag_size_m',        0.06)   # solo para pose, no se usa para filtro
        # Filtro por área en píxeles — más confiable sin calibración de cámara
        # Un tag de 6cm a ~80cm ocupa aprox 2500 px² en 640x480
        # Un tag de 6cm a ~30cm ocupa aprox 8000 px²
        # Ajustar min_tag_area_px según distancia de detección deseada
        self.declare_parameter('min_tag_area_px',   800)    # área mínima en px²

        # Mapa de IDs (sobreescribible desde YAML)
        self.declare_parameter('tag_no_pasar',     0)
        self.declare_parameter('tag_sin_salida',   1)
        self.declare_parameter('tag_vuelta_der',   2)
        self.declare_parameter('tag_vuelta_izq',   3)
        self.declare_parameter('tag_siga_frente',  4)
        self.declare_parameter('tag_alto',         5)

        family          = self.get_parameter('apriltag_family').value
        self.tag_size   = self.get_parameter('tag_size_m').value
        self.min_area   = self.get_parameter('min_tag_area_px').value

        # Construir mapa desde parámetros
        self.tag_map = {
            self.get_parameter('tag_no_pasar').value:    'NO_ENTER',
            self.get_parameter('tag_sin_salida').value:  'NO_ENTER',
            self.get_parameter('tag_vuelta_der').value:  'TURN_RIGHT',
            self.get_parameter('tag_vuelta_izq').value:  'TURN_LEFT',
            self.get_parameter('tag_siga_frente').value: 'STRAIGHT',
            self.get_parameter('tag_alto').value:        'STOP',
        }

        # ── Detector AprilTag ──────────────────────────────────────────
        if APRILTAG_AVAILABLE:
            self.detector = Detector(
                families=family,
                nthreads=2,
                quad_decimate=2.0,   # más rápido, menos preciso
                quad_sigma=0.0,
                refine_edges=1,
                decode_sharpening=0.25,
            )
        else:
            self.detector = None

        # Sin estimación de pose — usamos área de píxeles como filtro de distancia

        # ── Estado ─────────────────────────────────────────────────────
        self.current_cmd    = 'GO'
        self.current_tag_id = -1

        # ── QoS ────────────────────────────────────────────────────────
        qos_be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                            history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_re = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                            history=HistoryPolicy.KEEP_LAST, depth=5)

        self.sub = self.create_subscription(
            Image, '/camera/rgb/raw', self.cb_image, qos_be)

        self.pub_cmd      = self.create_publisher(String, '/sign/cmd',      qos_re)
        self.pub_detected = self.create_publisher(Bool,   '/sign/detected', qos_re)
        self.pub_tag_id   = self.create_publisher(Int32,  '/sign/tag_id',   qos_re)
        self.pub_debug    = self.create_publisher(Image,  '/sign/debug',    qos_be)

        self.bridge = CvBridge()
        self.get_logger().info(
            f'sign_detector_node listo — familia={family}  '
            f'tag_size={self.tag_size*100:.0f}cm  '
            f'min_area={self.min_area}px²  mapa={self.tag_map}')

    # ──────────────────────────────────────────────────────────────────
    def cb_image(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        gray  = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        debug = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        best_cmd    = 'GO'
        best_id     = -1
        detected    = False

        if self.detector is not None:
            # estimate_tag_pose=False — usamos área px² como filtro, no distancia
            detections = self.detector.detect(gray, estimate_tag_pose=False)

            for det in detections:
                corners = det.corners.astype(int)

                # Filtrar por área del tag en píxeles (opción A — sin calibración)
                area = float(cv2.contourArea(corners.astype(np.float32)))
                if area < self.min_area:
                    continue   # tag muy pequeño = demasiado lejos

                tag_id   = det.tag_id
                cmd      = self.tag_map.get(tag_id, 'GO')
                detected = True
                best_cmd = cmd
                best_id  = tag_id

                # Dibujar en debug
                color = CMD_COLORS.get(cmd, (200, 200, 200))
                cv2.polylines(debug, [corners], True, color, 2)
                cx = int(corners[:, 0].mean())
                cy = int(corners[:, 1].mean())
                cv2.putText(debug, f'ID:{tag_id} {cmd}',
                            (cx - 40, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                cv2.putText(debug, f'area:{area:.0f}px2',
                            (cx - 30, cy + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        self.current_cmd    = best_cmd
        self.current_tag_id = best_id

        # ── Publicar ───────────────────────────────────────────────────
        self.pub_cmd.publish(String(data=best_cmd))
        self.pub_detected.publish(Bool(data=detected))
        self.pub_tag_id.publish(Int32(data=best_id))

        # Overlay en debug
        color = CMD_COLORS.get(best_cmd, (150, 150, 150))
        cv2.putText(debug, f'SEÑAL: {best_cmd}',
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        dbg_msg = self.bridge.cv2_to_imgmsg(debug, encoding='bgr8')
        dbg_msg.header = msg.header
        self.pub_debug.publish(dbg_msg)


def main(args=None):
    rclpy.init(args=args)
    node = SignDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()