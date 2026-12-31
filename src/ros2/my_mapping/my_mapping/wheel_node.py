# 바퀴 노드: 모터를 돌리고, 모터 안의 엔코더(회전 각도)를 읽어 보낸다
#   받는 토픽: /drive_cmd [켜짐(1/0), 기본 속도], /pid_output
#   보내는 토픽: /wheel_degrees [왼쪽 각도, 오른쪽 각도] (앞으로 갈 때 +)
import signal
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, Int32MultiArray

from HandsON_BuildHat_API import Motor, MotorPair

LEFT_PORT = 'F'        # 왼쪽 바퀴 모터 포트
RIGHT_PORT = 'E'       # 오른쪽 바퀴 모터 포트
TIMEOUT = 0.5          # 이 시간(초) 동안 명령이 없으면 정지


def connect_motors():
    # 모터 인식이 늦을 수 있어 10초 동안 다시 확인한다
    for _ in range(20):
        try:
            return (MotorPair(LEFT_PORT, RIGHT_PORT), Motor(LEFT_PORT), Motor(RIGHT_PORT))
        except Exception as e:
            print(f'모터 기다리는 중... {e}', flush=True)
            time.sleep(0.5)
    raise SystemExit(f'모터를 찾지 못했습니다. {LEFT_PORT}, {RIGHT_PORT} 포트를 확인하세요.')


class WheelNode(Node):
    def __init__(self, pair, left_motor, right_motor):
        super().__init__('wheel_node')
        self.pair = pair
        self.left_motor = left_motor
        self.right_motor = right_motor
        self.declare_parameter('min_turn', 18)    # 제자리 회전 때 바퀴가 도는 최소 힘
        self.enabled = False
        self.base = 0
        self.output = 0.0
        self.cmd_time = 0.0
        self.pid_time = 0.0
        self.current = (0, 0)
        self.last_degrees = None
        self.moving = 0.0                         # 한 주기 동안 바퀴가 돈 각도
        self.boost = 0.0                          # 바퀴가 안 돌 때 더해 주는 힘
        self.publisher = self.create_publisher(Float32MultiArray, 'wheel_degrees', 10)
        self.create_subscription(Int32MultiArray, 'drive_cmd', self.cmd_callback, 1)
        self.create_subscription(Float32, 'pid_output', self.pid_callback, 1)
        self.create_timer(0.04, self.loop)
        self.get_logger().info('모터와 엔코더 연결됨')

    def cmd_callback(self, msg):
        self.enabled = bool(msg.data[0])
        self.base = int(msg.data[1])
        self.cmd_time = time.monotonic()

    def pid_callback(self, msg):
        self.output = msg.data
        self.pid_time = time.monotonic()

    def loop(self):
        now = time.monotonic()
        fresh = now - self.cmd_time < TIMEOUT and now - self.pid_time < TIMEOUT
        if self.enabled and fresh:
            turn = self.output
            if self.base == 0 and turn != 0:      # 힘이 너무 약하면 바퀴가 안 돈다
                if self.moving < 1:
                    self.boost = min(35.0, self.boost + 1.0)   # 안 돌면 조금씩 더 세게
                else:
                    self.boost = max(0.0, self.boost - 2.0)
                least = self.get_parameter('min_turn').value + self.boost
                turn = max(abs(turn), least) * (1 if turn > 0 else -1)
            else:
                self.boost = 0.0
            self.drive(self.base + turn, self.base - turn)
        else:
            self.boost = 0.0
            self.drive(0, 0)
        self.read_encoders()

    def drive(self, left, right):
        left = max(-100, min(100, int(left)))
        right = max(-100, min(100, int(right)))
        if (left, right) == self.current:
            return
        self.current = (left, right)
        if left == 0 and right == 0:
            self.pair.stop()
        else:
            self.pair.start_tank(left, right)

    def read_encoders(self):
        try:
            # 왼쪽 모터는 반대로 달려 있어 부호를 바꾼다
            left = -self.left_motor.get_degrees_counted()
            right = self.right_motor.get_degrees_counted()
        except IndexError:                        # 응답이 깨지면 이번 값은 버린다
            return
        if self.last_degrees is not None:
            self.moving = max(abs(left - self.last_degrees[0]), abs(right - self.last_degrees[1]))
        self.last_degrees = (left, right)
        msg = Float32MultiArray()
        msg.data = [float(left), float(right)]
        self.publisher.publish(msg)


def main(args=None):
    pair, left_motor, right_motor = connect_motors()
    node = None
    try:
        rclpy.init(args=args)
        node = WheelNode(pair, left_motor, right_motor)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        pair.stop()                               # 어떤 이유로 끝나도 모터 정지
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
