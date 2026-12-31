# ROS2 노드: 자이로, PID, 맵핑

자율주행 로봇보다 먼저 만든 ROS2 패키지 2개입니다. 같은 로봇에 자이로센서(BNO055)를 달아 씁니다.

## 패키지와 노드

| 패키지 | 노드 | 하는 일 |
| --- | --- | --- |
| `my_gyro` | `gyro_node` | 자이로센서에서 방향(Yaw)을 읽어 보냄 |
| `my_gyro` | `pid_node` | 목표 방향과의 차이로 좌우 바퀴 보정량을 계산함 |
| `my_gyro` | `graph_node` | 각도, 오차, 출력을 웹 그래프로 보여 줌 |
| `my_gyro` | `robot_drive_node` | 보정량만큼 바퀴를 돌림 |
| `my_mapping` | `wheel_node` | 바퀴를 돌리고, 바퀴가 돈 각도를 보냄 |
| `my_mapping` | `map_node` | 방향과 거리로 위치를 계산해 웹 지도에 그리고, 클릭과 글 명령으로 이동함 |

## 연결

```text
gyro_node --/gyro_angle--> pid_node --/pid_output--> robot_drive_node 또는 wheel_node
    |                          ^                              |
    |                          | /target_angle                | /wheel_degrees
    v                          |                              v
graph_node                 map_node <-------------------------+
                               |
                               +--/drive_cmd--> wheel_node
```

`map_node`도 `/gyro_angle`을 받습니다. `graph_node`는 목표, 오차, 출력도 함께 받습니다.

## 실행 방법

ROS2 Humble에서 `my_gyro`와 `my_mapping`을 작업 폴더의 `src`에 넣고 빌드합니다.

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select my_gyro my_mapping
source install/setup.bash
```

자이로와 PID로 똑바로 달리기입니다. `base_speed`를 0으로 하면 제자리에서 방향만 맞춥니다. 그래프는 브라우저에서 8002번 포트로 봅니다.

```bash
ros2 launch my_gyro all.launch.py base_speed:=30
```

맵핑입니다. `wheel_mm`은 바퀴 지름(mm)이고, 지도는 8003번 포트로 봅니다.

```bash
ros2 launch my_mapping map.launch.py wheel_mm:=88
```

두 가지를 동시에 켜지 않습니다. 같은 모터와 센서를 쓰기 때문입니다. `assistant_drive.py`나 `assistant_node.py`도 먼저 끕니다.
