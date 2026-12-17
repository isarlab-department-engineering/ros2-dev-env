"""FastSLAM 1.0 - passo 1: velocity motion model (Thrun, Probabilistic Robotics, cap. 5)."""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node

# ----- Parametri -----
N_PARTICLES = 100

ALPHA1 = 0.10   # rumore su v      dovuto a v
ALPHA2 = 0.01   # rumore su v      dovuto a omega
ALPHA3 = 0.20   # rumore su omega  dovuto a v
ALPHA4 = 0.10   # rumore su omega  dovuto a omega
ALPHA5 = 0.05   # rumore su gamma  dovuto a v
ALPHA6 = 0.05   # rumore su gamma  dovuto a omega

UPDATE_PERIOD = 0.1    # intervallo di propagazione [s]
MAX_DT = 1.0           # oltre questo dt il passo viene saltato [s]
V_MIN = 0.005          # sotto entrambe le soglie il robot e' considerato fermo [m/s]
OMEGA_MIN = 0.01       # [rad/s]
OMEGA_STRAIGHT = 1e-4  # sotto questo |omega_hat| si usa il moto rettilineo [rad/s]
PATH_MIN_STEP = 0.01   # distanza minima tra due punti di /odom_path [m]


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def sample(variance):
    """Campione da una gaussiana a media zero e varianza data."""
    return np.random.normal(0.0, math.sqrt(variance))


def sample_motion_model_velocity(pose, v, omega, dt):
    """Campiona la nuova posa (x, y, theta) dati la posa attuale e il controllo (v, omega)."""
    x, y, theta = pose
    v2, w2 = v * v, omega * omega

    v_hat = v + sample(ALPHA1 * v2 + ALPHA2 * w2)
    omega_hat = omega + sample(ALPHA3 * v2 + ALPHA4 * w2)
    gamma_hat = sample(ALPHA5 * v2 + ALPHA6 * w2)

    if abs(omega_hat) < OMEGA_STRAIGHT:
        x += v_hat * dt * math.cos(theta)
        y += v_hat * dt * math.sin(theta)
    else:
        r = v_hat / omega_hat
        x += -r * math.sin(theta) + r * math.sin(theta + omega_hat * dt)
        y += r * math.cos(theta) - r * math.cos(theta + omega_hat * dt)

    theta = normalize_angle(theta + omega_hat * dt + gamma_hat * dt)
    return np.array([x, y, theta])


class Particle:

    def __init__(self, pose, weight):
        self.pose = np.array(pose, dtype=float)   # x, y, theta
        self.weight = weight                      # usato nei prossimi passi
        self.landmarks = []                       # mappa della particella, nei prossimi passi


class MotionModelNode(Node):

    def __init__(self):
        super().__init__('motion_model')
        self.particles = []
        self.last_time = None
        self.path = Path()
        self.path.header.frame_id = 'odom'

        self.particles_pub = self.create_publisher(PoseArray, 'particles', 10)
        self.path_pub = self.create_publisher(Path, 'odom_path', 10)
        self.create_subscription(Odometry, 'odom', self.odom_callback, 10)

    def initialize(self, odom, t):
        p, q = odom.pose.pose.position, odom.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.particles = [Particle((p.x, p.y, yaw), 1.0 / N_PARTICLES)
                          for _ in range(N_PARTICLES)]
        self.last_time = t
        self.path.poses = []
        self.get_logger().info(
            f'{N_PARTICLES} particelle inizializzate in x={p.x:.2f} y={p.y:.2f} theta={yaw:.2f}')

    def odom_callback(self, odom):
        t = odom.header.stamp.sec + odom.header.stamp.nanosec * 1e-9

        # prima misura, oppure il tempo e' tornato indietro (simulazione riavviata)
        if self.last_time is None or t < self.last_time:
            self.initialize(odom, t)
            self.publish(odom)
            return

        dt = t - self.last_time
        if dt < UPDATE_PERIOD:
            return
        self.last_time = t

        v = odom.twist.twist.linear.x
        omega = odom.twist.twist.angular.z
        moving = abs(v) > V_MIN or abs(omega) > OMEGA_MIN

        if moving and dt <= MAX_DT:
            for particle in self.particles:
                particle.pose = sample_motion_model_velocity(particle.pose, v, omega, dt)

        self.publish(odom)

    def publish(self, odom):
        stamp = odom.header.stamp

        cloud = PoseArray()
        cloud.header.stamp = stamp
        cloud.header.frame_id = 'odom'
        for particle in self.particles:
            x, y, theta = particle.pose
            pose = Pose()
            pose.position.x, pose.position.y = float(x), float(y)
            pose.orientation.z = math.sin(theta / 2)
            pose.orientation.w = math.cos(theta / 2)
            cloud.poses.append(pose)
        self.particles_pub.publish(cloud)

        pos = odom.pose.pose.position
        last = self.path.poses[-1].pose.position if self.path.poses else None
        if last is None or math.hypot(pos.x - last.x, pos.y - last.y) > PATH_MIN_STEP:
            point = PoseStamped()
            point.header.stamp = stamp
            point.header.frame_id = 'odom'
            point.pose = odom.pose.pose
            self.path.poses.append(point)
        self.path.header.stamp = stamp
        self.path_pub.publish(self.path)


def main():
    rclpy.init()
    node = MotionModelNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()