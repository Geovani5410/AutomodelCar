#!/usr/bin/env python3
"""
camera_node.py  —  AutoModelCar · ROS2 Humble
==============================================
Captura frames de la webcam (/dev/video0 por defecto, configurable)
y los publica como sensor_msgs/Image en /camera/rgb/raw.

Tópicos publicados:
  /camera/rgb/raw      (sensor_msgs/Image)
  /camera/camera_info  (sensor_msgs/CameraInfo)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo


class CameraNode(Node):

    def __init__(self):
        super().__init__('camera_node')

        self.declare_parameter('device_id', 0)   # ← variable de launch
        self.declare_parameter('width',     640)
        self.declare_parameter('height',    480)
        self.declare_parameter('fps',       30)
        self.declare_parameter('frame_id',  'camera_link')

        dev    = self.get_parameter('device_id').value
        self.W = self.get_parameter('width').value
        self.H = self.get_parameter('height').value
        fps    = self.get_parameter('fps').value
        self.frame_id = self.get_parameter('frame_id').value

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1)

        self.pub_img  = self.create_publisher(Image,      '/camera/rgb/raw',    qos)
        self.pub_info = self.create_publisher(CameraInfo, '/camera/camera_info', qos)
        self.bridge   = CvBridge()

        # Abrir con backend V4L2 (mejor para webcam y SR300 en Ubuntu)
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.get_logger().warn(f'v4l2 falló para device {dev}, reintentando...')
            self.cap = cv2.VideoCapture(dev)
        if not self.cap.isOpened():
            raise RuntimeError(f'No se pudo abrir /dev/video{dev}')

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.H)
        self.cap.set(cv2.CAP_PROP_FPS,          fps)

        rw = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        rh = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(f'Cámara abierta: device={dev}  {rw}x{rh}  fps={fps}')

        self._info = self._build_info(rw, rh)
        self.create_timer(1.0 / fps, self.cb)

    def cb(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warn('Frame vacío')
            return
        now = self.get_clock().now().to_msg()
        msg = self.bridge.cv2_to_imgmsg(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), encoding='rgb8')
        msg.header.stamp    = now
        msg.header.frame_id = self.frame_id
        self._info.header   = msg.header
        self.pub_img.publish(msg)
        self.pub_info.publish(self._info)

    def _build_info(self, w, h):
        info = CameraInfo()
        info.width  = w
        info.height = h
        info.distortion_model = 'plumb_bob'
        fx = fy = float(w)
        cx, cy  = w / 2.0, h / 2.0
        info.k = [fx, 0., cx, 0., fy, cy, 0., 0., 1.]
        info.d = [0.] * 5
        info.r = [1., 0., 0., 0., 1., 0., 0., 0., 1.]
        info.p = [fx, 0., cx, 0., 0., fy, cy, 0., 0., 0., 1., 0.]
        return info

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()