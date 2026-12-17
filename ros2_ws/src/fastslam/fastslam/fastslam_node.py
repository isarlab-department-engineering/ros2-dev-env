"""FastSLAM 1.0 - passo 3: data association + EKF dei landmark (senza pesi ne' resampling)."""
import math
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose, PoseArray, PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

# ----- Parametri -----
N_PARTICLES = 100

ALPHA1 = 0.001
ALPHA2 = 0.0001
ALPHA3 = 0.002
ALPHA4 = 0.001
ALPHA5 = 0.0005
ALPHA6 = 0.0005

Q = np.diag([0.01, 0.001])   # rumore di misura su (r, phi)
GATE = 9.21                  # soglia su d2 (chi quadro, 2 gdl, 99%)
VIS_PARTICLE = 0             # particella di cui si disegna la mappa

UPDATE_PERIOD = 0.1    # passo massimo di propagazione [s]
SCAN_WAIT = 0.5        # quanto aspettare uno scan in ritardo prima di propagare senza [s]
MAX_DT = 1.0           # buco nell'odometria oltre il quale non si propaga [s]
V_MIN = 0.005          # soglie di robot fermo [m/s]
OMEGA_MIN = 0.01       # [rad/s]
OMEGA_STRAIGHT = 1e-4  # sotto questo |omega_hat| si usa il moto rettilineo [rad/s]
PATH_MIN_STEP = 0.01   # distanza minima tra due punti di /odom_path [m]


class Landmark:

    def __init__(self, mu, sigma):
        self.mu = mu          # media (2,)
        self.sigma = sigma    # covarianza (2, 2)


class Particle:

    def __init__(self, pose, weight):
        self.pose = np.array(pose, dtype=float)   # x, y, theta
        self.weight = weight                      # usato nel passo 4
        self.landmarks = []                       # mappa di questa particella


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def to_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


# ----- Motion model (identico al passo 2) -----

def sample(variance):
    return np.random.normal(0.0, math.sqrt(variance))


def sample_motion_model_velocity(pose, v, omega, dt):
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


# ----- Data association + EKF -----

def predict_measurement(pose, mu):
    """z_hat = h(pose, mu) = [sqrt(dx^2 + dy^2), atan2(dy, dx) - theta]"""
    dx, dy = mu[0] - pose[0], mu[1] - pose[1]
    return np.array([math.hypot(dx, dy), normalize_angle(math.atan2(dy, dx) - pose[2])])


def jacobian(pose, mu):
    """H = dh/dmu = [[dx/r, dy/r], [-dy/r^2, dx/r^2]]"""
    dx, dy = mu[0] - pose[0], mu[1] - pose[1]
    r2 = max(dx * dx + dy * dy, 1e-12)
    r = math.sqrt(r2)
    return np.array([[dx / r, dy / r],
                     [-dy / r2, dx / r2]])


def innovation(z, z_hat):
    """nu = z - z_hat, con l'angolo in [-pi, pi]"""
    return np.array([z[0] - z_hat[0], normalize_angle(z[1] - z_hat[1])])


def associate(particle, measurements):
    """Ritorna (matches, new): coppie (misura, landmark) e misure senza landmark."""
    candidates = []
    for j, lm in enumerate(particle.landmarks):
        z_hat = predict_measurement(particle.pose, lm.mu)
        H = jacobian(particle.pose, lm.mu)
        S_inv = np.linalg.inv(H @ lm.sigma @ H.T + Q)      # S = H Sigma H^T + Q
        for i, z in enumerate(measurements):
            nu = innovation(z, z_hat)
            d2 = nu @ S_inv @ nu                           # d2 = nu^T S^-1 nu
            if d2 < GATE:
                candidates.append((d2, i, j))

    # uno a uno, partendo dalle coppie con d2 minore
    matches, used_z, used_lm = [], set(), set()
    for _, i, j in sorted(candidates):
        if i not in used_z and j not in used_lm:
            matches.append((i, j))
            used_z.add(i)
            used_lm.add(j)

    new = [i for i in range(len(measurements)) if i not in used_z]
    return matches, new


def initialize_landmark(pose, z):
    """mu = posa + r * [cos(theta + phi), sin(theta + phi)],  Sigma = H^-1 Q H^-T"""
    r, phi = z
    x, y, theta = pose
    mu = np.array([x + r * math.cos(theta + phi), y + r * math.sin(theta + phi)])
    H_inv = np.linalg.inv(jacobian(pose, mu))
    return Landmark(mu, H_inv @ Q @ H_inv.T)


def update_landmark(pose, lm, z):
    """K = Sigma H^T S^-1,  mu = mu + K nu,  Sigma = (I - K H) Sigma"""
    H = jacobian(pose, lm.mu)
    S = H @ lm.sigma @ H.T + Q
    K = lm.sigma @ H.T @ np.linalg.inv(S)
    lm.mu = lm.mu + K @ innovation(z, predict_measurement(pose, lm.mu))
    sigma = (np.eye(2) - K @ H) @ lm.sigma
    lm.sigma = 0.5 * (sigma + sigma.T)   # simmetrizza


def process_measurements(particle, measurements):
    """Passo 3 completo per una particella. Non tocca ne' la posa ne' il peso."""
    matches, new = associate(particle, measurements)
    for i, j in matches:
        update_landmark(particle.pose, particle.landmarks[j], measurements[i])
    # i nuovi si aggiungono dopo, cosi' non partecipano all'associazione di questo scan
    for i in new:
        particle.landmarks.append(initialize_landmark(particle.pose, measurements[i]))


# ----- Nodo ROS -----

class FastSlamNode(Node):

    def __init__(self):
        super().__init__('fastslam')
        self.particles = []
        self.time = None            # istante a cui si riferiscono le pose delle particelle
        self.odom_buffer = deque()  # (t, v, omega) non ancora consumati
        self.scan_queue = deque()   # (t, misure) in attesa dell'odometria
        self.last_odom_time = None
        self.path = Path()
        self.path.header.frame_id = 'odom'

        self.particles_pub = self.create_publisher(PoseArray, 'particles', 10)
        self.path_pub = self.create_publisher(Path, 'odom_path', 10)
        self.landmarks_pub = self.create_publisher(MarkerArray, 'landmarks', 10)
        self.create_subscription(Odometry, 'odom', self.odom_callback, 50)
        self.create_subscription(PoseArray, 'cylinders', self.cylinders_callback, 10)

    def reset(self, odom, t):
        p, q = odom.pose.pose.position, odom.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.particles = [Particle((p.x, p.y, yaw), 1.0 / N_PARTICLES)
                          for _ in range(N_PARTICLES)]
        self.time = t
        self.odom_buffer.clear()
        self.scan_queue.clear()
        self.path.poses = []
        self.get_logger().info(f'{N_PARTICLES} particelle inizializzate')

    def odom_callback(self, odom):
        t = to_seconds(odom.header.stamp)
        if self.last_odom_time is None or t < self.last_odom_time:   # avvio o sim riavviata
            self.reset(odom, t)
        else:
            self.odom_buffer.append((t, odom.twist.twist.linear.x, odom.twist.twist.angular.z))
        self.last_odom_time = t
        self.add_to_path(odom)
        self.process()

    def cylinders_callback(self, msg):
        if self.time is None:
            return
        t = to_seconds(msg.header.stamp)
        if t < self.time - 1e-6:
            self.get_logger().warn(f'scan in ritardo di {self.time - t:.2f} s, scartato',
                                   throttle_duration_sec=2.0)
            return
        # (x, y) -> (r, phi)
        measurements = [(math.hypot(p.position.x, p.position.y),
                         math.atan2(p.position.y, p.position.x)) for p in msg.poses]
        self.scan_queue.append((t, measurements))
        self.process()

    def process(self):
        """Avanza nel tempo, fermandosi esattamente al timestamp di ogni scan in coda."""
        while True:
            target = self.time + UPDATE_PERIOD
            scan_due = bool(self.scan_queue) and self.scan_queue[0][0] <= target
            if scan_due:
                target = max(self.scan_queue[0][0], self.time)
                if self.last_odom_time < target:
                    return   # l'odometria non e' ancora arrivata allo scan: resta in coda
            elif not self.scan_queue and self.last_odom_time < target + SCAN_WAIT:
                return       # potrebbe ancora arrivare uno scan precedente a target
            elif self.last_odom_time < target:
                return

            self.propagate_to(target)
            if scan_due:
                _, measurements = self.scan_queue.popleft()
                for particle in self.particles:
                    process_measurements(particle, measurements)
                self.log_landmarks()
            self.publish()

    def propagate_to(self, target):
        dt = target - self.time
        # velocita' media dei messaggi di odometria nell'intervallo (time, target]
        samples = [(v, w) for t, v, w in self.odom_buffer if t <= target]
        if not samples and self.odom_buffer:
            samples = [self.odom_buffer[0][1:]]
        gap = self.odom_buffer[0][0] - self.time if self.odom_buffer else 0.0
        while self.odom_buffer and self.odom_buffer[0][0] <= target:
            self.odom_buffer.popleft()
        self.time = target

        if dt <= 0 or not samples or gap > MAX_DT:
            return
        v, omega = np.mean(samples, axis=0)
        if abs(v) > V_MIN or abs(omega) > OMEGA_MIN:
            for particle in self.particles:
                particle.pose = sample_motion_model_velocity(particle.pose, v, omega, dt)

    def log_landmarks(self):
        counts = [len(p.landmarks) for p in self.particles]
        self.get_logger().info(
            f'landmark: particella {VIS_PARTICLE} = {counts[VIS_PARTICLE]}, '
            f'min = {min(counts)}, max = {max(counts)}', throttle_duration_sec=2.0)

    # ----- Visualizzazione -----

    def add_to_path(self, odom):
        pos = odom.pose.pose.position
        last = self.path.poses[-1].pose.position if self.path.poses else None
        if last is None or math.hypot(pos.x - last.x, pos.y - last.y) > PATH_MIN_STEP:
            point = PoseStamped()
            point.header = odom.header
            point.header.frame_id = 'odom'
            point.pose = odom.pose.pose
            self.path.poses.append(point)

    def publish(self):
        stamp = rclpy.time.Time(nanoseconds=int(self.time * 1e9)).to_msg()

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

        self.path.header.stamp = stamp
        self.path_pub.publish(self.path)
        self.landmarks_pub.publish(self.landmark_markers())

    def landmark_markers(self):
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        z = 0.55   # sopra i cilindri rossi del detector, altrimenti restano nascosti
        for j, lm in enumerate(self.particles[VIS_PARTICLE].landmarks):
            mx, my = float(lm.mu[0]), float(lm.mu[1])

            center = self.new_marker('centro', j, Marker.SPHERE)
            center.pose.position.x, center.pose.position.y, center.pose.position.z = mx, my, z
            center.scale.x = center.scale.y = center.scale.z = 0.04
            center.color.g = 1.0

            # ellisse al 95%: semiassi = sqrt(5.991 * autovalori), direzioni = autovettori
            values, vectors = np.linalg.eigh(lm.sigma)
            axes = vectors @ np.diag(np.sqrt(5.991 * np.maximum(values, 0.0)))
            ellipse = self.new_marker('ellisse', j, Marker.LINE_STRIP)
            ellipse.scale.x = 0.01
            ellipse.color.g = ellipse.color.b = 1.0
            for a in np.linspace(0, 2 * math.pi, 40):
                p = lm.mu + axes @ [math.cos(a), math.sin(a)]
                ellipse.points.append(Point(x=float(p[0]), y=float(p[1]), z=z))

            label = self.new_marker('indice', j, Marker.TEXT_VIEW_FACING)
            label.pose.position.x, label.pose.position.y, label.pose.position.z = mx, my, z + 0.2
            label.scale.z = 0.15
            label.color.r = label.color.g = label.color.b = 1.0
            label.text = str(j)

            markers.markers += [center, ellipse, label]
        return markers

    def new_marker(self, namespace, j, marker_type):
        m = Marker()
        m.header.frame_id = 'odom'
        m.ns, m.id, m.type = namespace, j, marker_type
        m.pose.orientation.w = 1.0
        m.color.a = 1.0
        return m


def main():
    rclpy.init()
    node = FastSlamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()