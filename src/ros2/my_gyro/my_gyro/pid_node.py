# PID 노드: /gyro_angle과 /target_angle의 차이로 보정량을 계산한다
# 결과는 /pid_error, /pid_output으로 보낸다
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32


class PidNode(Node):
    def __init__(self):
        super().__init__('pid_node')
        self.declare_parameter('kp', 1.5)
        self.declare_parameter('ki', 0.3)
        self.declare_parameter('kd', 0.05)
        self.declare_parameter('limit', 40.0)     # 출력 한계
        self.target = 0.0
        self.integral = 0.0
        self.last_angle = None
        self.last_time = None
        self.error_pub = self.create_publisher(Float32, 'pid_error', 10)
        self.output_pub = self.create_publisher(Float32, 'pid_output', 10)
        self.create_subscription(Float32, 'gyro_angle', self.gyro_callback, 10)
        self.create_subscription(Float32, 'target_angle', self.target_callback, 10)
        self.get_logger().info('PID 준비됨, 목표 0도')

    def target_callback(self, msg):
        self.target = msg.data
        self.integral = 0.0
        self.get_logger().info(f'목표 각도: {self.target:.1f}도')

    def gyro_callback(self, msg):
        now = time.monotonic()
        angle = msg.data
        kp = self.get_parameter('kp').value
        ki = self.get_parameter('ki').value
        kd = self.get_parameter('kd').value
        limit = self.get_parameter('limit').value

        error = self.target - angle
        derivative = 0.0
        dt = 0.0
        if self.last_time is not None:
            dt = now - self.last_time
            if dt > 0:                            # 각도로 미분해 목표 변경 때 튀지 않게
                derivative = -(angle - self.last_angle) / dt
        self.last_time = now
        self.last_angle = angle

        # PID = Kp x 오차 + Ki x 오차의 누적 + Kd x 오차의 변화
        integral = self.integral + error * dt
        output = kp * error + ki * integral + kd * derivative
        if abs(output) < limit:                   # 한계에 닿으면 누적을 멈춘다
            self.integral = integral
        output = max(-limit, min(limit, output))

        self.send(self.error_pub, error)
        self.send(self.output_pub, output)

    @staticmethod
    def send(publisher, value):
        msg = Float32()
        msg.data = float(value)
        publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PidNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
