# 학습한 best.pt로 물체가 잘 잡히는지 카메라로 확인: 실행(▶) 후 노트북 브라우저에서 http://localhost:8000
# 끝내기: 터미널에서 Ctrl+C
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'       # 이 젯슨은 GPU 메모리 오류가 나서 CPU로 실행

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

DESKTOP = Path(__file__).resolve().parent
MODEL = DESKTOP / 'best.pt'         # 나중에 ROS2에서 쓸 모델 경로
CONF = 0.5                          # 이 확률보다 높을 때만 네모를 그린다
PORT = 8000

state = {'frame': None, 'time': 0.0, 'jpg': None}

PAGE = '''<!doctype html><meta charset=utf-8><title>YOLO 확인</title>
<body style="background:#222;text-align:center;margin:16px"><img id=v style="width:800px;max-width:95%">
<script>const v=document.getElementById('v'),show=()=>{v.src='/jpg?'+Date.now()};
v.onload=()=>setTimeout(show,60);v.onerror=()=>setTimeout(show,1000);show()</script>'''


class Web(BaseHTTPRequestHandler):
    def do_GET(self):
        jpg = self.path.startswith('/jpg')
        body = state['jpg'] if jpg else PAGE.encode()
        self.send_response(200 if body else 503)
        self.send_header('Content-Type', 'image/jpeg' if jpg else 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body or b'')))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body or b'')

    def log_message(self, *args):
        pass


def read_camera(camera):
    while True:
        ok, frame = camera.read()
        if not ok:
            return
        state['frame'], state['time'] = frame, time.monotonic()


def draw(frame, result, fps):
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        text = f'{result.names[int(box.cls[0])]} {float(box.conf[0]):.2f}'
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(frame, text, (x1, max(y1 - 8, 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f'found: {len(result.boxes)}   {fps:.1f} fps', (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return frame


def main():
    if not MODEL.exists():
        raise SystemExit(f'best.pt를 이 폴더에 넣어 주세요: {DESKTOP}')
    from ultralytics import YOLO
    model = YOLO(str(MODEL))
    camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not camera.isOpened():
        raise SystemExit('카메라를 열 수 없습니다. 카메라를 쓰는 다른 프로그램을 끄세요.')
    threading.Thread(target=read_camera, args=(camera,), daemon=True).start()
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Web)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f'찾는 물체: {list(model.names.values())}')
    print(f'브라우저에서 열기: http://localhost:{PORT}', flush=True)
    began = last = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if now - max(state['time'], began) > 5:
                raise SystemExit('카메라에서 사진을 받지 못했습니다.')
            if state['frame'] is None or state['time'] <= last:
                time.sleep(0.005)
                continue
            last, frame = state['time'], state['frame'].copy()
            result = model.predict(frame, imgsz=416, conf=CONF, device='cpu', verbose=False)[0]
            draw(frame, result, 1 / (time.monotonic() - now))
            state['jpg'] = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
