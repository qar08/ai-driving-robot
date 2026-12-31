# YOLO 물체 인식 실습

직접 찍은 마우스 사진 59장으로 YOLOv8n을 학습하고, 로봇 카메라로 마우스를 찾는 실습입니다.

| 순서 | 파일 | 하는 일 |
| --- | --- | --- |
| 1 | `yolo_capture.py` | 웹 화면에서 스페이스바로 사진을 찍어 저장함 |
| 2 | (Roboflow) | 사진 속 마우스에 네모를 그려 정답을 표시하고, YOLOv8 형식 zip으로 받음 |
| 3 | `train.py` | 같은 폴더의 zip을 풀어 20번 반복 학습함 |
| 4 | `yolo_check.py` | 학습한 `best.pt`로 카메라 화면에서 마우스를 찾아 네모를 그림 |

`train.py`와 `yolo_check.py`를 쓰려면 `ultralytics`가 필요합니다.
