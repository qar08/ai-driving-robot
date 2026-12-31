# 자이로센서 노드: BNO055의 요(yaw) 각도를 읽어 /gyro_angle로 보낸다
# 시작할 때 방향이 0도, 오른쪽으로 돌면 +, 왼쪽으로 돌면 -
import struct
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32

from my_gyro.bno055 import BNO055


class GyroNode(Node):
    def __init__(self, imu):
        super().__init__('gyro_node')
        self.imu = imu
        self.angle = 0.0
        self.last_yaw = None
        self.publisher = self.create_publisher(Float32, 'gyro_angle', 10)
        self.timer = self.create_timer(0.02, self.timer_callback)
        self.get_logger().info('자이로센서 연결됨')

    def timer_callback(self):
        try:
            yaw = struct.unpack('<h', self.imu._read(0x1A, 2))[0] / 16.0
        except OSError as e:
            self.get_logger().warn(f'센서 읽기 실패: {e}')
            return
        if self.last_yaw is not None:      # 359도 -> 0도에서 끊기지 않게 누적
            self.angle += (yaw - self.last_yaw + 180) % 360 - 180
        self.last_yaw = yaw
        msg = Float32()
        msg.data = float(self.angle)
        self.publisher.publish(msg)


def main(args=None):
    with BNO055(bus=7, addr=0x29) as imu:
        # 모터 자석의 영향을 받지 않도록 지자기를 쓰지 않는 IMU 모드로 변경
        imu._write(0x3D, 0x00)
        time.sleep(0.05)
        imu._write(0x3D, 0x08)
        time.sleep(1.5)                    # 이때 차를 움직이지 말 것
        rclpy.init(args=args)
        node = GyroNode(imu)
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
