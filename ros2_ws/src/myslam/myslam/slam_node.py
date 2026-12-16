"""ROS 2 node that subscribes to odometry and laser scan messages."""

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class OdomScanSubscriber(Node):
    """Subscribe to /odom and /scan."""

    def __init__(self) -> None:
        super().__init__('odom_scan_subscriber')

        self.odom_subscription = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10,
        )
        self.scan_subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            qos_profile_sensor_data,
        )

        self.get_logger().info('Subscribed to /odom and /scan')

    def odom_callback(self, message: Odometry) -> None:
        """Handle an odometry message."""
        position = message.pose.pose.position
        self.get_logger().info(
            f'Odometry: x={position.x:.3f}, y={position.y:.3f}'
        )

    def scan_callback(self, message: LaserScan) -> None:
        """Handle a laser scan message."""
        valid_ranges = [
            distance
            for distance in message.ranges
            if message.range_min <= distance <= message.range_max
        ]
        self.get_logger().info(
            f'Laser scan: {len(valid_ranges)}/{len(message.ranges)} '
            'valid ranges'
        )


def main(args=None) -> None:
    """Initialize ROS 2 and spin the node."""
    rclpy.init(args=args)
    node = OdomScanSubscriber()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
