# /motor_ctrl 토픽으로 받은 [왼쪽 속도, 오른쪽 속도]로 빌드햇 모터를 돌린다
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

from HandsON_BuildHat_API import MotorPair

topic_name = 'motor_ctrl'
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


class DriveNode(Node):
    def __init__(self, motor_pair):
        super().__init__('drive_node')
        self.motor_pair = motor_pair
        self.current = (0, 0)
        self.last_time = time.monotonic()
        self.subscription = self.create_subscription(
            Int32MultiArray,
            topic_name,
            self.drive_callback,
            10)
        self.timer = self.create_timer(0.1, self.check_timeout)
        self.get_logger().info('모터 연결됨, 명령을 기다립니다')

    def drive_callback(self, msg):
        if len(msg.data) != 2:
            self.get_logger().warn('명령은 [왼쪽, 오른쪽] 두 개여야 합니다')
            return
        self.last_time = time.monotonic()
        self.drive(*(max(-100, min(100, int(v))) for v in msg.data))

    def check_timeout(self):
        if self.current != (0, 0) and time.monotonic() - self.last_time > TIMEOUT:
            self.get_logger().warn('명령이 끊겨 정지합니다')
            self.drive(0, 0)

    def drive(self, left, right):
        if (left, right) == self.current:
            return                           # 같은 명령은 다시 보내지 않는다
        self.current = (left, right)
        if left == 0 and right == 0:
            self.motor_pair.stop()
        else:
            self.motor_pair.start_tank(left, right)
        self.get_logger().info(f'왼쪽 {left}, 오른쪽 {right}')


def main(args=None):
    motor_pair = connect_motors()
    node = None
    try:
        rclpy.init(args=args)
        node = DriveNode(motor_pair)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        motor_pair.stop()                    # 어떤 이유로 끝나도 모터 정지
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
