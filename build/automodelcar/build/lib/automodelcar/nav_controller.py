#!/usr/bin/env python3
"""
nav_controller_node.py  —  AutoModelCar · ROS2 Humble
======================================================
Controlador de navegación autónoma.

Recibe:
  /lane/error         (std_msgs/Float64)  — error lateral en píxeles
  /lane/detected      (std_msgs/Bool)
  /sign/cmd           (std_msgs/String)   — comando de señal (STOP, SLOW, GO...)
  /obstacle/detected  (std_msgs/Bool)
  /obstacle/distance  (std_msgs/Float64)  — distancia ToF en mm

Publica (interfaz TMR-2022):
  /speed              (std_msgs/Float64)  — velocidad lineal deseada [m/s]
  /steering           (std_msgs/Float64)  — ángulo servo [0–180°] (90=centro)

PID de dirección:
  error_px  → PID → corrección_deg → steering_deg = 90 + corrección
  El error positivo (carril a la derecha) → girar a la derecha (> 90°)
  El error negativo (carril a la izquierda) → girar a la izquierda (< 90°)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from std_msgs.msg import Float64, Bool, String


# ── PID simple ────────────────────────────────────────────────────────
class PID:
    def __init__(self, kp, ki, kd, out_min, out_max):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_min = out_min
        self.out_max = out_max
        self._integral   = 0.0
        self._prev_error = 0.0

    def reset(self):
        self._integral   = 0.0
        self._prev_error = 0.0

    def compute(self, error, dt):
        if dt <= 0:
            return 0.0
        self._integral   += error * dt
        derivative        = (error - self._prev_error) / dt
        self._prev_error  = error

        # Anti-windup: clipar integral
        max_int = (self.out_max - self.out_min) / (2.0 * self.ki + 1e-9)
        self._integral = max(-max_int, min(max_int, self._integral))

        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        return max(self.out_min, min(self.out_max, output))


# ─────────────────────────────────────────────────────────────────────
class NavControllerNode(Node):

    def __init__(self):
        super().__init__('nav_controller_node')

        # ── Parámetros PID ─────────────────────────────────────────────
        # Unidades: error en píxeles → corrección en grados de servo
        # Ajustar kp/ki/kd en pista real
        self.declare_parameter('pid_kp',         0.08)   # ganancia proporcional
        self.declare_parameter('pid_ki',         0.001)  # ganancia integral
        self.declare_parameter('pid_kd',         0.02)   # ganancia derivativa
        self.declare_parameter('pid_max_deg',    40.0)   # ±40° máx corrección
        self.declare_parameter('ctrl_freq',      20.0)   # Hz del loop de control

        # ── Parámetros de velocidad ────────────────────────────────────
        self.declare_parameter('speed_normal',   0.3)    # m/s en recta
        self.declare_parameter('speed_turn',     0.15)   # m/s en curva
        self.declare_parameter('speed_slow',     0.1)    # m/s por señal SLOW
        self.declare_parameter('speed_stop',     0.0)    # m/s STOP
        self.declare_parameter('turn_threshold_px', 60.0)  # error a partir del cual se frena

        # ── Servo ──────────────────────────────────────────────────────
        self.declare_parameter('servo_center',   90.0)   # grados (calibrado)
        self.declare_parameter('servo_min',       0.0)
        self.declare_parameter('servo_max',      180.0)

        # Leer parámetros
        kp       = self.get_parameter('pid_kp').value
        ki       = self.get_parameter('pid_ki').value
        kd       = self.get_parameter('pid_kd').value
        max_deg  = self.get_parameter('pid_max_deg').value
        freq     = self.get_parameter('ctrl_freq').value

        self.speed_normal  = self.get_parameter('speed_normal').value
        self.speed_turn    = self.get_parameter('speed_turn').value
        self.speed_slow    = self.get_parameter('speed_slow').value
        self.speed_stop    = self.get_parameter('speed_stop').value
        self.turn_thr      = self.get_parameter('turn_threshold_px').value

        self.servo_center  = self.get_parameter('servo_center').value
        self.servo_min     = self.get_parameter('servo_min').value
        self.servo_max     = self.get_parameter('servo_max').value

        # ── PID ────────────────────────────────────────────────────────
        self.pid = PID(kp, ki, kd, -max_deg, max_deg)
        self._dt = 1.0 / freq

        # ── Estado ─────────────────────────────────────────────────────
        self.lane_error      = 0.0
        self.lane_detected   = False
        self.obstacle_near   = False
        self.obstacle_dist   = float('inf')
        self.sign_cmd        = 'GO'

        # Umbrales ToF para velocidad
        self.declare_parameter('tof_stop_mm', 300.0)
        self.declare_parameter('tof_slow_mm', 600.0)
        self.tof_stop = self.get_parameter('tof_stop_mm').value
        self.tof_slow = self.get_parameter('tof_slow_mm').value

        # ── QoS ────────────────────────────────────────────────────────
        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_re = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST, depth=5)

        # ── Subscripciones ─────────────────────────────────────────────
        self.create_subscription(Float64, '/lane/error',        self.cb_lane_error,    qos_be)
        self.create_subscription(Bool,    '/lane/detected',     self.cb_lane_detected, qos_re)
        self.create_subscription(String,  '/sign/cmd',          self.cb_sign,          qos_re)
        self.create_subscription(Bool,    '/obstacle/detected', self.cb_obs_det,       qos_re)
        self.create_subscription(Float64, '/obstacle/distance', self.cb_obs_dist,      qos_re)

        # ── Publicaciones ──────────────────────────────────────────────
        self.pub_speed    = self.create_publisher(Float64, '/speed',    qos_re)
        self.pub_steering = self.create_publisher(Float64, '/steering', qos_re)

        # ── Loop de control ────────────────────────────────────────────
        self.create_timer(self._dt, self.control_loop)
        self.get_logger().info(
            f'nav_controller_node listo — PID kp={kp} ki={ki} kd={kd}  '
            f'freq={freq}Hz  servo_center={self.servo_center}°'
        )

    # ──────────────────────────────────────────────────────────────────
    # Callbacks de subscripciones
    def cb_lane_error(self,    msg): self.lane_error    = msg.data
    def cb_lane_detected(self, msg): self.lane_detected = msg.data
    def cb_sign(self,          msg): self.sign_cmd      = msg.data.upper()
    def cb_obs_det(self,       msg): self.obstacle_near = msg.data
    def cb_obs_dist(self,      msg): self.obstacle_dist = msg.data

    # ──────────────────────────────────────────────────────────────────
    def control_loop(self):
        """Loop principal — se ejecuta a ctrl_freq Hz."""

        # ── 1. Calcular steering via PID ───────────────────────────────
        if self.lane_detected:
            correction = self.pid.compute(self.lane_error, self._dt)
        else:
            # Sin carril: mantener recto, resetear integral
            correction = 0.0
            self.pid.reset()

        steering_deg = self.servo_center + correction
        steering_deg = max(self.servo_min, min(self.servo_max, steering_deg))

        # ── 2. Calcular velocidad ──────────────────────────────────────
        speed = self._compute_speed(steering_deg)

        # ── 3. Publicar ────────────────────────────────────────────────
        self.pub_speed.publish(Float64(data=speed))
        self.pub_steering.publish(Float64(data=steering_deg))

        self.get_logger().debug(
            f'error={self.lane_error:+.1f}px  '
            f'steering={steering_deg:.1f}°  '
            f'speed={speed:.2f}m/s  '
            f'sign={self.sign_cmd}  '
            f'obs={self.obstacle_near}({self.obstacle_dist:.0f}mm)'
        )

    # ──────────────────────────────────────────────────────────────────
    def _compute_speed(self, steering_deg: float) -> float:
        """
        Lógica de velocidad con prioridad:
          1. STOP por señal
          2. STOP por obstáculo ToF cerca
          3. SLOW por obstáculo moderado o señal SLOW
          4. Frenado en curva pronunciada
          5. Velocidad normal
        """
        # Prioridad 1: señal de parada
        if self.sign_cmd == 'STOP':
            return self.speed_stop

        # Prioridad 2: obstáculo muy cerca (ToF)
        if self.obstacle_dist < self.tof_stop:
            return self.speed_stop

        # Prioridad 3: obstáculo moderado o señal lenta
        if self.obstacle_dist < self.tof_slow or self.sign_cmd == 'SLOW':
            return self.speed_slow

        # Prioridad 4: curva pronunciada (gran desviación del servo)
        deviation = abs(steering_deg - self.servo_center)
        if deviation > self.turn_thr / 2:
            return self.speed_turn

        # Prioridad 5: normal
        return self.speed_normal


def main(args=None):
    rclpy.init(args=args)
    node = NavControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()