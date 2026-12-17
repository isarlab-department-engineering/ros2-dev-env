"""Estrae i cilindri da /scan e pubblica i loro centri in base_footprint."""
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, Pose, PoseArray
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

RADIUS = 0.15        # raggio dei cilindri [m]
JUMP = 0.10          # salto tra due punti che separa due oggetti [m]
MIN_POINTS = 5       # punti minimi per cluster
MAX_DISTANCE = 2.7   # distanza massima di un cilindro [m]
MAX_ERROR = 0.020    # errore massimo del fit del cerchio [m]


def make_clusters(scan):
    """Converte lo scan in punti x,y e li divide in cluster."""
    clusters, current = [], []
    for i, r in enumerate(scan.ranges):
        valid = scan.range_min < r < scan.range_max
        if valid:
            a = scan.angle_min + i * scan.angle_increment
            p = np.array([r * np.cos(a), r * np.sin(a)])
        if current and (not valid or np.linalg.norm(p - current[-1]) > JUMP):
            clusters.append(current)
            current = []
        if valid:
            current.append(p)
    if current:
        clusters.append(current)

    # la scansione e' a 360 gradi: ultimo e primo cluster possono essere lo stesso oggetto
    if len(clusters) > 1 and np.linalg.norm(clusters[-1][-1] - clusters[0][0]) < JUMP:
        clusters[0] = clusters.pop() + clusters[0]
    return [np.array(c) for c in clusters]


def find_cylinder(points):
    """Ritorna il centro (x, y) se il cluster e' un cilindro, altrimenti None."""
    if len(points) < MIN_POINTS:
        return None
    width = np.linalg.norm(points[-1] - points[0])
    if not 0.08 < width < 2 * RADIUS + 0.05:
        return None

    # fit di un cerchio di raggio noto (Gauss-Newton), partendo da dietro i punti
    mean = points.mean(axis=0)
    c = mean + 0.75 * RADIUS * mean / np.linalg.norm(mean)
    for _ in range(15):
        diff = c - points
        dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-9)
        J = diff / dist[:, None]
        c = c - np.linalg.lstsq(J, dist - RADIUS, rcond=None)[0]

    error = np.sqrt(np.mean((np.linalg.norm(c - points, axis=1) - RADIUS) ** 2))
    line_error = np.linalg.svd(points - mean, compute_uv=False)[-1] / np.sqrt(len(points))

    if not error < MAX_ERROR or error > 0.7 * line_error:    # non e' un cerchio / e' un muro
        return None
    if not np.linalg.norm(mean) < np.linalg.norm(c) < MAX_DISTANCE:  # concavo / troppo lontano
        return None
    return c


class CylinderExtractor(Node):

    def __init__(self):
        super().__init__('cylinder_extractor')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pose_pub = self.create_publisher(PoseArray, 'cylinders', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'cylinder_markers', 10)
        self.create_subscription(LaserScan, 'scan', self.scan_callback,
                                 qos_profile_sensor_data)

    def scan_callback(self, scan):
        try:
            tf = self.tf_buffer.lookup_transform(
                'base_footprint', scan.header.frame_id, Time.from_msg(scan.header.stamp))
        except TransformException as e:
            self.get_logger().warn(f'TF non disponibile: {e}', throttle_duration_sec=2.0)
            return

        poses = PoseArray()
        poses.header.stamp = scan.header.stamp
        poses.header.frame_id = 'base_footprint'
        markers = MarkerArray()

        for points in make_clusters(scan):
            center = find_cylinder(points)
            if center is None:
                continue

            p = PointStamped(header=scan.header)
            p.point.x, p.point.y = float(center[0]), float(center[1])
            p = do_transform_point(p, tf).point

            pose = Pose()
            pose.position.x, pose.position.y = p.x, p.y
            poses.poses.append(pose)

            m = Marker(header=poses.header, id=len(markers.markers), type=Marker.CYLINDER)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = p.x, p.y, 0.25
            m.scale.x, m.scale.y, m.scale.z = 2 * RADIUS, 2 * RADIUS, 0.5
            m.color.r, m.color.a = 1.0, 0.6
            m.lifetime = Duration(seconds=0.4).to_msg()
            markers.markers.append(m)

        self.pose_pub.publish(poses)
        self.marker_pub.publish(markers)


def main():
    rclpy.init()
    try:
        rclpy.spin(CylinderExtractor())
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()