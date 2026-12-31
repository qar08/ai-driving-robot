# 로봇 주행 노드: /pid_output만큼 좌우 속도를 다르게 해서 모터를 돌린다
import signal
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32

from HandsON_BuildHat_API import MotorPair

LEFT_PORT = 'F'        # 왼쪽 바퀴 모터 포트
RIGHT_PORT = 'E'       # 오른쪽 바퀴 모터 포트
TIMEOUT = 0.5          # 이 시간(초) 동안 명령이 없으면 정지


def connect_motors():
    # 모터 인식이 늦을 수 있어 10초 동안 다시 확인한다
    for _ in range(20):
        try:
            return MotorPair(LEFT_PORT, RIGHT_PORT)
        except Exception as e:
            print(f'모터 기다리는 중... {e}', flush=True)
            time.sleep(0.5)
    raise SystemExit(f'모터를 찾지 못했습니다. {LEFT_PORT}, {RIGHT_PORT} 포트를 확인하세요.')


class RobotDriveNode(Node):
    def __init__(self, motor_pair):
        super().__init__('robot_drive_node')
        self.motor_pair = motor_pair
        self.declare_parameter('base_speed', 0)   # 0이면 제자리에서 방향만 맞춘다
        self.current = (0, 0)
        self.last_time = time.monotonic()
        self.create_subscription(Float32, 'pid_output', self.output_callback, 1)
        self.create_timer(0.1, self.check_timeout)
        self.get_logger().info('모터 연결됨')

    def output_callback(self, msg):
        self.last_time = time.monotonic()
        base = self.get_parameter('base_speed').value
        self.drive(base + msg.data, base - msg.data)

    def check_timeout(self):
        if self.current != (0, 0) and time.monotonic() - self.last_time > TIMEOUT:
            self.get_logger().warn('PID 값이 끊겨 정지합니다')
            self.drive(0, 0)

    def drive(self, left, right):
        left = max(-100, min(100, int(left)))
        right = max(-100, min(100, int(right)))
        if (left, right) == self.current:
            return
        self.current = (left, right)
        if left == 0 and right == 0:
            self.motor_pair.stop()
        else:
            self.motor_pair.start_tank(left, right)


def main(args=None):
    motor_pair = connect_motors()
    node = None
    try:
        rclpy.init(args=args)
        node = RobotDriveNode(motor_pair)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        motor_pair.stop()                         # 어떤 이유로 끝나도 모터 정지
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
