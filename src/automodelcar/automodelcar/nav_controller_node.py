#!/usr/bin/env python3
"""
nav_controller_node.py  —  AutoModelCar · ROS2 Humble
======================================================
Controlador de navegación con máquina de estados para intersecciones.

Estados:
  FOLLOWING  → siguiendo carril normalmente
  APPROACH   → detectó intersección, reduciendo velocidad
  STOPPED    → parado 3 s (regla RoboUAQ 1.7)
  MANEUVER   → ejecutando giro/recto según señal
  BLOCKED    → señal NO_ENTER o obstáculo STOP

Suscripciones:
  /lane/error         (Float64)
  /lane/detected      (Bool)
  /sign/cmd           (String)   — GO | TURN_RIGHT | TURN_LEFT | STRAIGHT | NO_ENTER | STOP
  /obstacle/zone      (String)   — CLEAR | SLOW | STOP

Publicaciones:
  /speed              (Float64)  — m/s
  /steering           (Float64)  — grados [0-180] (90=centro)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from enum import Enum, auto

from std_msgs.msg import Float64, Bool, String


# ── PID ───────────────────────────────────────────────────────────────
class PID:
    def __init__(self, kp, ki, kd, out_min, out_max):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_min, self.out_max = out_min, out_max
        self._integral = 0.0
        self._prev     = 0.0

    def reset(self):
        self._integral = 0.0
        self._prev     = 0.0

    def compute(self, error, dt):
        if dt <= 0:
            return 0.0
        self._integral += error * dt
        max_i = (self.out_max - self.out_min) / (2.0 * (self.ki or 1e-9))
        self._integral = max(-max_i, min(max_i, self._integral))
        deriv = (error - self._prev) / dt
        self._prev = error
        out = self.kp * error + self.ki * self._integral + self.kd * deriv
        return max(self.out_min, min(self.out_max, out))


# ── Estados ───────────────────────────────────────────────────────────
class State(Enum):
    FOLLOWING = auto()   # siguiendo el carril
    APPROACH  = auto()   # acercándose a intersección
    STOPPED   = auto()   # parado N segundos (regla 1.7)
    MANEUVER  = auto()   # ejecutando giro
    BLOCKED   = auto()   # no_enter / stop final


class NavControllerNode(Node):

    def __init__(self):
        super().__init__('nav_controller_node')

        # ── Parámetros ─────────────────────────────────────────────────
        self.declare_parameter('pid_kp',               0.08)
        self.declare_parameter('pid_ki',               0.001)
        self.declare_parameter('pid_kd',               0.02)
        self.declare_parameter('pid_max_deg',          40.0)
        self.declare_parameter('ctrl_freq',            20.0)
        self.declare_parameter('speed_normal',          0.3)
        self.declare_parameter('speed_turn',            0.15)
        self.declare_parameter('speed_slow',            0.1)
        self.declare_parameter('speed_stop',            0.0)
        self.declare_parameter('turn_threshold_px',    60.0)
        self.declare_parameter('servo_center',         90.0)
        self.declare_parameter('servo_min',             0.0)
        self.declare_parameter('servo_max',           180.0)
        self.declare_parameter('tof_stop_mm',         300.0)
        self.declare_parameter('tof_slow_mm',         600.0)
        # Regla 1.7 RoboUAQ: 3s. Para TMR: 0.0
        self.declare_parameter('intersection_stop_s',   3.0)
        self.declare_parameter('competition',         'tmr')
        # Duración estimada de un giro en intersección (segundos)
        self.declare_parameter('maneuver_duration_s',   2.0)
        # Umbral de pérdida de carril para detectar intersección
        self.declare_parameter('intersection_no_lane_s', 0.5)

        kp  = self.get_parameter('pid_kp').value
        ki  = self.get_parameter('pid_ki').value
        kd  = self.get_parameter('pid_kd').value
        md  = self.get_parameter('pid_max_deg').value
        freq = self.get_parameter('ctrl_freq').value

        self.speed_normal = self.get_parameter('speed_normal').value
        self.speed_turn   = self.get_parameter('speed_turn').value
        self.speed_slow   = self.get_parameter('speed_slow').value
        self.speed_stop   = self.get_parameter('speed_stop').value
        self.turn_thr     = self.get_parameter('turn_threshold_px').value
        self.sc           = self.get_parameter('servo_center').value
        self.smin         = self.get_parameter('servo_min').value
        self.smax         = self.get_parameter('servo_max').value
        self.stop_s       = self.get_parameter('intersection_stop_s').value
        self.competition  = self.get_parameter('competition').value
        self.maneuver_dur = self.get_parameter('maneuver_duration_s').value
        self.no_lane_thr  = self.get_parameter('intersection_no_lane_s').value

        self._dt = 1.0 / freq
        self.pid = PID(kp, ki, kd, -md, md)

        # ── Estado ─────────────────────────────────────────────────────
        self.state          = State.FOLLOWING
        self.lane_error     = 0.0
        self.lane_detected  = False
        self.sign_cmd       = 'GO'
        self.obstacle_zone  = 'CLEAR'

        # Temporizadores de estado
        self._no_lane_timer  = 0.0   # tiempo sin carril
        self._stop_timer     = 0.0   # tiempo parado en intersección
        self._maneuver_timer = 0.0   # tiempo ejecutando giro
        self._maneuver_cmd   = 'STRAIGHT'

        # ── QoS ────────────────────────────────────────────────────────
        qos_be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                            history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_re = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                            history=HistoryPolicy.KEEP_LAST, depth=5)

        self.create_subscription(Float64, '/lane/error',      self.cb_err,  qos_be)
        self.create_subscription(Bool,    '/lane/detected',   self.cb_lane, qos_re)
        self.create_subscription(String,  '/sign/cmd',        self.cb_sign, qos_re)
        self.create_subscription(String,  '/obstacle/zone',   self.cb_obs,  qos_re)

        self.pub_speed    = self.create_publisher(Float64, '/speed',    qos_re)
        self.pub_steering = self.create_publisher(Float64, '/steering', qos_re)

        self.create_timer(self._dt, self.control_loop)

        self.get_logger().info(
            f'nav_controller [{self.competition.upper()}] — '
            f'PID({kp},{ki},{kd})  stop_s={self.stop_s}s  freq={freq}Hz')

    # ── Callbacks ─────────────────────────────────────────────────────
    def cb_err(self,  msg): self.lane_error    = msg.data
    def cb_lane(self, msg): self.lane_detected = msg.data
    def cb_sign(self, msg): self.sign_cmd      = msg.data.upper()
    def cb_obs(self,  msg): self.obstacle_zone = msg.data.upper()

    # ── Loop principal ─────────────────────────────────────────────────
    def control_loop(self):
        speed, steering = self._run_state_machine()
        steering = max(self.smin, min(self.smax, steering))
        self.pub_speed.publish(Float64(data=speed))
        self.pub_steering.publish(Float64(data=steering))

        self.get_logger().debug(
            f'[{self.state.name}] err={self.lane_error:+.0f}px '
            f'steer={steering:.1f}° spd={speed:.2f} '
            f'sign={self.sign_cmd} obs={self.obstacle_zone}')

    # ──────────────────────────────────────────────────────────────────
    def _run_state_machine(self):
        dt = self._dt

        # ── BLOCKED ───────────────────────────────────────────────────
        if self.state == State.BLOCKED:
            return self.speed_stop, self.sc

        # ── Obstáculo STOP siempre tiene prioridad ─────────────────────
        if self.obstacle_zone == 'STOP':
            return self.speed_stop, self.sc

        # ── FOLLOWING ─────────────────────────────────────────────────
        if self.state == State.FOLLOWING:
            # Detectar intersección: pierde el carril por N segundos
            if not self.lane_detected:
                self._no_lane_timer += dt
                if self._no_lane_timer >= self.no_lane_thr:
                    self._enter_intersection()
            else:
                self._no_lane_timer = 0.0

            speed    = self._speed_from_obstacle()
            steering = self._pid_steering()
            return speed, steering

        # ── APPROACH ──────────────────────────────────────────────────
        elif self.state == State.APPROACH:
            # Frenar y esperar señal clara antes de parar
            if self.sign_cmd not in ('GO',):
                self._stop_timer = 0.0
                self.state       = State.STOPPED
                self.get_logger().info(
                    f'Intersección: STOP {self.stop_s}s — señal={self.sign_cmd}')
            return self.speed_slow, self.sc

        # ── STOPPED ───────────────────────────────────────────────────
        elif self.state == State.STOPPED:
            self._stop_timer += dt
            if self._stop_timer >= self.stop_s:
                self._execute_maneuver()
            return self.speed_stop, self.sc

        # ── MANEUVER ──────────────────────────────────────────────────
        elif self.state == State.MANEUVER:
            self._maneuver_timer += dt
            speed, steering = self._maneuver_output()
            if self._maneuver_timer >= self.maneuver_dur:
                self.state = State.FOLLOWING
                self.pid.reset()
                self._no_lane_timer = 0.0
                self.get_logger().info('Maniobra completada → FOLLOWING')
            return speed, steering

        return self.speed_stop, self.sc

    # ──────────────────────────────────────────────────────────────────
    def _enter_intersection(self):
        if self.competition == 'robouaq' and self.stop_s > 0:
            self.state = State.APPROACH
            self.get_logger().info('Intersección detectada → APPROACH')
        else:
            # TMR: no requiere parada, continuar recto
            self.state = State.MANEUVER
            self._maneuver_cmd   = 'STRAIGHT'
            self._maneuver_timer = 0.0

    def _execute_maneuver(self):
        cmd = self.sign_cmd
        if cmd == 'NO_ENTER':
            self.state = State.BLOCKED
            self.get_logger().warn('Señal NO_ENTER — bloqueado')
            return
        if cmd == 'STOP':
            self.state = State.BLOCKED
            self.get_logger().info('Señal ALTO — punto de llegada, detenido')
            return

        self._maneuver_cmd   = cmd if cmd in ('TURN_RIGHT', 'TURN_LEFT', 'STRAIGHT') else 'STRAIGHT'
        self._maneuver_timer = 0.0
        self.state           = State.MANEUVER
        self.get_logger().info(f'Ejecutando maniobra: {self._maneuver_cmd}')

    def _maneuver_output(self):
        if self._maneuver_cmd == 'TURN_RIGHT':
            # Girar derecha: servo al máximo derecho, velocidad lenta
            return self.speed_turn, self.smax - 10.0
        elif self._maneuver_cmd == 'TURN_LEFT':
            # Girar izquierda: servo al máximo izquierdo
            return self.speed_turn, self.smin + 10.0
        else:
            # Recto
            return self.speed_turn, self.sc

    def _pid_steering(self):
        if self.lane_detected:
            corr = self.pid.compute(self.lane_error, self._dt)
        else:
            corr = 0.0
            self.pid.reset()
        return self.sc + corr

    def _speed_from_obstacle(self):
        if self.obstacle_zone == 'SLOW':
            return self.speed_slow
        deviation = abs(self._pid_steering() - self.sc)
        if deviation > self.turn_thr / 2:
            return self.speed_turn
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