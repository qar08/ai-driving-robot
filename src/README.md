# 코드

- `assistant_drive.py`: 실행하는 파일. 웹 화면(GUI), AI 대화, 지도와 현재 위치, 자동 녹화
- `final_drive.py`: 차선 인식, 조향, 갈림길, STOP. `assistant_drive.py`가 불러 씁니다.
- `assistant_node.py`: 위 프로그램을 ROS2에 연결하는 노드. ROS2로 쓸 때 `assistant_drive.py` 대신 실행합니다.

세 파일은 같은 폴더에 있어야 합니다.

- [`ros2`](ros2/README.md): 자이로, PID, 맵핑 ROS2 패키지
- [`ros2/practice`](ros2/practice/README.md): 메시지 주고받기, 키보드 조종 실습
- [`yolo`](yolo/README.md): YOLO 물체 인식 실습
- [`lane_v1`](lane_v1/README.md): 차선 주행 이전 버전

## ROS2 노드 (`assistant_node.py`)

| 토픽 | 형식 | 하는 일 |
| --- | --- | --- |
| `/assistant/command` | std_msgs/String | "학교로 가줘", "멈춰" 같은 명령을 받음 |
| `/assistant/status` | std_msgs/String | 상태, 목적지, 위치를 보냄 |
| `/assistant/message` | std_msgs/String | 대화창에 나온 말을 보냄 |
| `/assistant/pose` | geometry_msgs/Pose2D | 지도에서의 위치와 방향을 보냄 |
| `/assistant/image/compressed` | sensor_msgs/CompressedImage | 카메라 화면을 보냄 |

```bash
source /opt/ros/humble/setup.bash
python3 assistant_node.py
```

다른 터미널에서 명령을 보냅니다. 안전을 위해 주행 중에는 `http://localhost:8000` 화면을 열어 두어야 합니다.

```bash
ros2 topic pub --once /assistant/command std_msgs/msg/String "{data: '학교로 가줘'}"
```
