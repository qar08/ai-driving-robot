# 키보드 입력을 읽어 /motor_ctrl 토픽으로 [왼쪽 속도, 오른쪽 속도]를 보낸다
import os
import select
import sys
import termios
import tty

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

topic_name = 'motor_ctrl'

HELP = """
w: 전진   x: 후진   a: 좌회전   d: 우회전
s 또는 스페이스: 정지
e: 속도 올리기   q: 속도 내리기   Ctrl+C: 종료
"""

# 키: (왼쪽 방향, 오른쪽 방향)
MOVES = {
    'w': (1, 1),
    'x': (-1, -1),
    'a': (-1, 1),
    'd': (1, -1),
    's': (0, 0),
    ' ': (0, 0),
}


class KeyboardNode(Node):
    def __init__(self):
        super().__init__('keyboard_node')
        self.publisher = self.create_publisher(Int32MultiArray, topic_name, 10)
        self.speed = 30
        self.move = (0, 0)
        self.timer = self.create_timer(0.1, self.timer_callback)

    def timer_callback(self):
        # 눌린 키가 있으면 읽고, 현재 명령을 0.1초마다 보낸다
        if select.select([sys.stdin], [], [], 0)[0]:
            for key in os.read(sys.stdin.fileno(), 32).decode(errors='ignore').lower():
                self.handle_key(key)
        self.send()

    def handle_key(self, key):
        if key in MOVES:
            self.move = MOVES[key]
        elif key == 'e':
            self.speed = min(100, self.speed + 10)
        elif key == 'q':
            self.speed = max(10, self.speed - 10)
        else:
            return
        self.get_logger().info(f'속도 {self.speed}, 명령 {self.command()}')

    def command(self):
        return [self.move[0] * self.speed, self.move[1] * self.speed]

    def send(self):
        msg = Int32MultiArray()
        msg.data = self.command()
        self.publisher.publish(msg)


def main(args=None):
    old_settings = termios.tcgetattr(sys.stdin)
    rclpy.init(args=args)
    node = KeyboardNode()
    print(HELP)
    try:
        tty.setcbreak(sys.stdin.fileno())    # 엔터 없이 키를 바로 읽는다
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
