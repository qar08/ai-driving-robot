# ROS2 기초 실습

| 파일 | 하는 일 |
| --- | --- |
| `my_talker.py` | `/chatter` 토픽으로 1초마다 글을 보냄 |
| `my_listener.py` | `/chatter`로 온 글을 받아 보여 줌 |
| `keyboard_node.py` | 키보드 입력을 바퀴 속도로 바꿔 `/motor_ctrl`로 보냄 |
| `drive_node.py` | `/motor_ctrl`을 받아 바퀴를 돌림. 명령이 0.5초 끊기면 정지함 |

터미널을 두 개 열고 각각 실행합니다.

```bash
source /opt/ros/humble/setup.bash
python3 drive_node.py
```

```bash
source /opt/ros/humble/setup.bash
python3 keyboard_node.py
```

조종 키: `w` 전진, `x` 후진, `a` 좌회전, `d` 우회전, `s` 정지, `e` 빠르게, `q` 느리게
