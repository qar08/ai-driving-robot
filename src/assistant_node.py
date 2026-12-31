# ROS2 노드: assistant_drive.py(주행, 지도, AI 대화, 웹 화면)를 ROS2에 연결한다
# assistant_drive.py, final_drive.py와 같은 폴더에 두고 실행: python3 assistant_node.py
# assistant_drive.py와 동시에 켜지 않는다 (이 파일이 함께 실행함). 안전을 위해 주행 중에는 http://localhost:8000 화면을 열어 둔다
#
# 받는 토픽: /assistant/command (std_msgs/String)  예: "학교로 가줘", "멈춰"
# 보내는 토픽: /assistant/status (std_msgs/String)  상태, 목적지, 위치
#            /assistant/message (std_msgs/String)  대화창에 나온 말
#            /assistant/pose (geometry_msgs/Pose2D)  지도에서의 위치. x는 오른쪽, y는 위쪽(m), theta는 지도 오른쪽이 0이고 반시계 방향이 +(rad)
#            /assistant/image/compressed (sensor_msgs/CompressedImage)  선을 표시한 카메라 화면
import math
import threading

import rclpy
from geometry_msgs.msg import Pose2D
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

import assistant_drive as A


class AssistantNode(Node):
    def __init__(self):
        super().__init__('assistant_node')
        self.create_subscription(String, '/assistant/command', self.command, 10)
        self.status = self.create_publisher(String, '/assistant/status', 10)
        self.message = self.create_publisher(String, '/assistant/message', 10)
        self.pose = self.create_publisher(Pose2D, '/assistant/pose', 10)
        self.image = self.create_publisher(CompressedImage, '/assistant/image/compressed', 1)
        self.sent, self.last_jpg = 0, None
        self.create_timer(0.2, self.send_fast)
        self.create_timer(1.0, lambda: self.status.publish(String(data=A.app.report())))
        self.get_logger().info('ROS2 노드 준비됨: /assistant/command 로 "학교로 가줘"를 보내세요')

    def command(self, msg):
        text = msg.data.strip()[:200]
        if text:
            self.get_logger().info(f'명령 받음: {text}')
            A.app.hear(text)

    def send_fast(self):
        now = A.app.view(self.sent)
        turn = -math.radians(now['turn'])                           # 지도는 시계 방향이 +, ROS는 반시계 방향이 +
        self.pose.publish(Pose2D(x=float(now['x']) / 100, y=-float(now['y']) / 100, theta=math.atan2(math.sin(turn), math.cos(turn))))
        for m in now['messages']:
            self.message.publish(String(data=f"{m['who']}: {m['text']}"))
        self.sent += len(now['messages'])
        jpg = A.D.state['jpg']
        if jpg is not None and jpg is not self.last_jpg:
            self.last_jpg = jpg
            picture = CompressedImage(format='jpeg', data=jpg)
            picture.header.stamp = self.get_clock().now().to_msg()
            self.image.publish(picture)


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)      # Ctrl+C는 assistant_drive가 받아 모터를 먼저 멈춤
    node = AssistantNode()

    def spin():
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass

    worker = threading.Thread(target=spin, daemon=True)
    worker.start()
    try:
        A.main()
    finally:
        rclpy.try_shutdown()
        worker.join(2)


if __name__ == '__main__':
    main()
