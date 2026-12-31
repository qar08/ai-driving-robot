# AI 자율주행 로봇

“학교로 가줘”라고 말하면 노란 차선을 따라 달리고, 갈림길에서 방향을 골라 STOP 표지판 앞에 멈추는 레고 로봇입니다. 카메라로 길을 보고, 로봇 안에서 도는 AI와 웹 화면으로 대화합니다.

![완성 사진](photos/main.jpg)

트랙 위를 달리는 로봇입니다. 오른쪽 아래 빨간 표지판이 STOP입니다.

## 작동 영상

“학교로 가줘”라고 하고 STOP 앞에 멈출 때까지입니다. 재생 버튼을 누르세요.

https://github.com/user-attachments/assets/65717ded-8e38-4f82-8d56-957564de2bd7

같은 주행을 로봇이 본 화면입니다. 오른쪽은 지도에서의 로봇 위치입니다.

https://github.com/user-attachments/assets/3f51a486-bbc2-4234-bfbf-812a73d5d44c

## 1. 왜 만들었나요?

자율주행 수업의 최종 과제로 만들었습니다. 버튼으로 조종하는 대신, 목적지를 말하면 로봇이 스스로 찾아가게 하고 싶었습니다.

## 2. 어떻게 작동하나요?

1. 웹 화면에 “학교로 가줘” 또는 “집으로 가줘”라고 입력하면 목적지가 정해지고 출발합니다.
2. 카메라 사진에서 노란 선을 찾아 도로 가운데를 따라 달립니다. 안 보이는 선은 바퀴가 굴러간 거리로 위치를 계산해 기억합니다.
3. T자 갈림길에서 학교는 왼쪽, 집은 오른쪽으로 돕니다.
4. 빨간 STOP 표지판 앞에서 멈추고 도착을 알려 줍니다.

![처리 흐름](schemes/flow.png)

### 화면 (GUI)

![실제 웹 화면](photos/screen.jpg)

로봇을 조종하는 실제 웹 화면입니다. 카메라 칸은 주변 사람이 나오지 않게 흐리게 했습니다.

- **목적지 지도**: 로봇이 지금 어디쯤인지 보여 줍니다.
- **카메라**: 로봇이 보는 도로와, 찾은 노란 선을 보여 줍니다.
- **AI 어시스턴트 대화**: 글로 말하거나 버튼을 눌러 목적지를 정합니다.
- **출발, 긴급 정지**: 바로 출발하거나 멈춥니다.

화면 코드는 [`src/assistant_drive.py`](src/assistant_drive.py) 안에 있습니다.

### ROS2 노드

| 노드 | 하는 일 |
| --- | --- |
| [`assistant_node`](src/assistant_node.py) | 이 로봇을 ROS2에 연결함. 명령을 받고 상태, 위치, 카메라 화면을 보냄 |
| [`gyro_node`](src/ros2/my_gyro/my_gyro/gyro_node.py) | 자이로센서로 방향을 읽음 |
| [`pid_node`](src/ros2/my_gyro/my_gyro/pid_node.py) | 목표 방향과의 차이로 바퀴 보정량을 계산함 |
| [`graph_node`](src/ros2/my_gyro/my_gyro/graph_node.py) | 각도와 PID 값을 그래프로 보여 줌 |
| [`robot_drive_node`](src/ros2/my_gyro/my_gyro/robot_drive_node.py) | 보정량만큼 바퀴를 돌림 |
| [`wheel_node`](src/ros2/my_mapping/my_mapping/wheel_node.py) | 바퀴를 돌리고 돈 각도를 보냄 |
| [`map_node`](src/ros2/my_mapping/my_mapping/map_node.py) | 방향과 거리로 위치를 계산해 지도를 그림 |

자이로, PID, 맵핑 노드는 먼저 만든 별도 프로그램입니다. 연결 그림과 실행 방법은 [ROS2 설명](src/ros2/README.md)에 있습니다.

### 지금까지 한 실습

| 순서 | 실습 | 코드 |
| --- | --- | --- |
| 1 | ROS2로 메시지 주고받기, 키보드로 조종하기 | [`src/ros2/practice`](src/ros2/practice/README.md) |
| 2 | 자이로와 PID로 방향 맞추기, 지도 그리기 | [`src/ros2`](src/ros2/README.md) |
| 3 | 카메라로 노란 선 사이 달리기 | [`src/lane_v1`](src/lane_v1/README.md) |
| 4 | YOLO로 물체 찾기 | [`src/yolo`](src/yolo/README.md) |
| 5 | 최종 과제: 말로 목적지를 정하는 자율주행 | [`src`](src/README.md) |

## 3. 사용한 것

| 부품 또는 프로그램 | 하는 일 |
| --- | --- |
| Jetson Orin Nano | 카메라 영상 처리와 AI 실행 |
| Build HAT과 레고 모터 2개 | 바퀴를 돌리고 굴러간 거리를 잼 |
| USB 카메라 | 앞쪽 도로를 찍음 |
| Python, OpenCV | 노란 선, 마커, STOP 표지판 찾기 |
| YOLOv8, Roboflow | 물체 인식 실습 |
| Ollama (qwen2.5:1.5b) | 사람의 말을 이해하고 대답 |
| ROS2 Humble | 노드끼리 값을 주고받음 |
| BNO055 자이로센서 | 로봇의 방향을 잼 (자이로, PID, 맵핑 노드에서 사용) |

## 4. 실행 방법

1. 왼쪽 바퀴 모터는 F, 오른쪽 바퀴 모터는 E 포트에 꽂고 USB 카메라를 연결합니다.
2. 젯슨에 Python 3, OpenCV, NumPy, HandsON_BuildHat_API, Ollama를 준비하고 AI 모델을 받습니다.

   ```bash
   ollama pull qwen2.5:1.5b
   ```

3. `src` 폴더의 파일 두 개를 같은 폴더에 두고 실행합니다.

   ```bash
   cd src
   python3 assistant_drive.py
   ```

4. 로봇을 출발점 가운데에 놓고, 브라우저에서 `http://localhost:8000`을 엽니다.
5. “학교로 가줘” 또는 “집으로 가줘”를 누릅니다. 멈출 때는 긴급 정지를 누릅니다.

지도와 거리는 사진 속 트랙에 맞춘 값입니다. 트랙이나 로봇의 크기가 다르면 코드 위쪽의 숫자를 바꿔야 합니다.

## 5. 어려웠던 점과 해결 방법

| 문제 | 원인 | 해결 방법 |
| --- | --- | --- |
| 코너에서 너무 일찍 꺾음 | 실제 속도와 카메라 위치를 잘못 넣음 | 바퀴 회전으로 실제 거리를 재고 카메라 위치를 다시 계산함 |
| 좌우로 흔들리고 가다 서다 함 | 목표점이 너무 가깝고 바퀴 힘 조절이 셈 | 목표점을 13cm에서 16cm로 늘리고 힘 조절을 줄임 |
| STOP 표지판을 못 알아봄 | 조명 때문에 빨간색이 분홍색으로 보임 | 도로 위의 붉은 기가 도는 종이도 표지판으로 인정함 |
| 4번째 코너에서 턱에 걸림 | 뾰족한 안쪽 모서리에 너무 붙어서 돎 | 그 코너만 더 바깥으로 돌게 고침 |
| 갈림길을 돌다가 안쪽 턱에 걸려 멈춤 | 힘이 약한 안쪽 바퀴가 서 버려 제자리에서 돌듯 좁게 돎 | 바퀴가 서 있으면 움직일 때까지 힘을 키움 |
| 갈림길을 돈 뒤 바깥 선을 밟음 | 좌우 여유가 2cm 남짓인데 4cm나 바깥으로 돌게 함 | 2cm로 줄이고, 천천히 가운데로 돌아오게 함 |

## 6. 더 해 보고 싶은 것

- 조명과 출발 위치를 바꿔 가며 여러 번 달려 성공률 재기
- STOP 표지판을 색 대신 YOLO로 찾기
- 트랙이 바뀌어도 로봇이 스스로 지도 만들기

## 7. 도움받은 자료

- 수업 자료: 레고 모터 사용법, 마커와 STOP 표지판, 자이로센서 읽기 코드(`bno055.py`)
- Claude (AI 도구): 코드 작성과 수정, 가상 트랙 시험, 이 소개 글 작성
- [Ultralytics YOLOv8](https://docs.ultralytics.com), [Roboflow](https://roboflow.com): 물체 인식 학습
- [OpenCV](https://opencv.org): 영상 처리
- [Ollama](https://ollama.com): 로봇 안에서 AI 실행

## 폴더 안내

| 폴더 | 내용 |
| --- | --- |
| [`src`](src) | 코드 |
| [`photos`](photos) | 작품 사진 |
| [`video`](video/video.md) | 작동 영상 |
| [`schemes`](schemes) | 회로도, 배선도, 설계 그림 |
| [`models`](models) | 3D 프린팅, 레이저 커팅 파일 |
| [`other`](other) | 그 밖의 자료 |
| [`docs`](docs/dev-log.md) | 작업 일지 |
