# 자이로 맵핑에 필요한 노드 4개를 한 번에 실행한다
# 사용법: ros2 launch my_mapping map.launch.py wheel_mm:=88
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    wheel_mm = ParameterValue(LaunchConfiguration('wheel_mm'), value_type=float)
    return LaunchDescription([
        DeclareLaunchArgument('wheel_mm', default_value='88.0'),
        Node(package='my_gyro', executable='gyro_node', output='screen'),
        Node(package='my_gyro', executable='pid_node', output='screen'),
        Node(package='my_mapping', executable='wheel_node', output='screen'),
        Node(package='my_mapping', executable='map_node', output='screen',
             parameters=[{'wheel_mm': wheel_mm}]),
    ])
