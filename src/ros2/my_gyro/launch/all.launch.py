# 노드 4개를 한 번에 실행한다
# 사용법: ros2 launch my_gyro all.launch.py base_speed:=30
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    base_speed = ParameterValue(LaunchConfiguration('base_speed'), value_type=int)
    return LaunchDescription([
        DeclareLaunchArgument('base_speed', default_value='0'),
        Node(package='my_gyro', executable='gyro_node', output='screen'),
        Node(package='my_gyro', executable='pid_node', output='screen'),
        Node(package='my_gyro', executable='graph_node', output='screen'),
        Node(package='my_gyro', executable='robot_drive_node', output='screen',
             parameters=[{'base_speed': base_speed}]),
    ])
