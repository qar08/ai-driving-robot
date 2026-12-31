# 양쪽 노란 선 사이 주행: VS Code에서 실행(▶)하고 브라우저로 http://localhost:8000 을 연다
# 카메라, 조향, 모터 노드를 한 번에 켠다. 끝내기: 터미널에서 Ctrl+C
import math
import os
import signal
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from std_msgs.msg import Int32MultiArray

# ---------------- 로봇 치수 (cm, 자로 재서 넣으면 정확해짐) ----------------
CAMERA_HEIGHT = 12.6   # 바닥에서 렌즈까지 높이
WHEEL_GAP = 14.0       # 왼쪽 바퀴와 오른쪽 바퀴 가운데 사이 거리
CAMERA_AHEAD = 7.0     # 바퀴 축에서 렌즈까지 앞으로 나온 거리
TOP_SPEED = 65.0       # 명령 100일 때 1초에 가는 거리
LAG = 0.15             # 사진을 찍고 바퀴가 실제로 움직이기까지 걸리는 시간(초)

# ---------------- 인식 설정값 ----------------
# 노란색 라인 검출 HSV 범위 (환경/조명에 따라 튜닝 필요, 수업 값은 [0, 60, 100])
YELLOW_LOWER = np.array([18, 70, 100])
YELLOW_UPPER = np.array([40, 255, 255])
# 이보다 어두우면 검은 도로로 봄. 노란 선은 검은 도로 옆에 있을 때만 인정 (바닥, 상자 무시)
ROAD_V = 110
FOCAL = 210            # 렌즈 초점거리(픽셀, 가로 320 기준)
HORIZON = 35           # 지평선 높이(픽셀, 세로 240 기준). 출발 전 멈춰 있을 때 스스로 맞춤
SEE = 50               # 이보다 먼 선은 무시 (cm)
WIDE = 2.8             # 양쪽 선까지 거리의 합이 도로 폭 절반의 이 배수보다 크면 가까운 선만 믿음
SWING = 200            # 향하는 방향이 1초에 바뀔 수 있는 최대 각도
AIM = 13.0             # 바퀴 축에서 이만큼 앞의 도로 가운데를 향해 감 (cm). 흔들리면 키움


class LaneFinder:
    """양쪽 노란 선을 바닥 좌표(cm, 바퀴 축이 원점, x 오른쪽, z 앞)로 바꿔 기억해 두고,
    바퀴가 지나갈 자리의 도로 가운데를 찾는다. 카메라 바로 밑은 안 보이므로 지나온 선을 기억해서 쓴다"""

    def __init__(self):
        self.horizon = HORIZON
        self.half = 11.7                     # 도로 폭의 절반 (출발 전에 스스로 맞춤)
        self.lines = [np.zeros((0, 2)), np.zeros((0, 2))]     # 기억한 [왼쪽 선, 오른쪽 선]
        self.sent = deque()                  # 아직 바퀴에 나타나지 않은 명령 (시각, 왼쪽, 오른쪽)
        self.wheels = (0, 0)
        self.time = None
        self.aim = 0.0

    def to_floor(self, x, y):
        z = CAMERA_HEIGHT * FOCAL / (y - self.horizon)
        return np.stack([(x - 160) * z / FOCAL, z + CAMERA_AHEAD], axis=1)

    @staticmethod
    def moved(points, left, right, dt):
        """바퀴가 dt초 동안 굴렀을 때, 로봇에서 본 점들의 새 위치"""
        go = (left + right) / 200 * TOP_SPEED * dt
        turn = (left - right) / 100 * TOP_SPEED / WHEEL_GAP * dt        # + 오른쪽
        c, s = math.cos(turn), math.sin(turn)
        x, z = points[:, 0] - go * math.sin(turn / 2), points[:, 1] - go * math.cos(turn / 2)
        return np.stack([x * c - z * s, x * s + z * c], axis=1)

    def calibrate(self, mask):
        """직선 도로에 멈춰 있을 때: 두 선이 만나는 높이(지평선)와 도로 폭을 잰다"""
        ys, widths = [], []
        for y in range(236, 60, -2):          # 가까운 줄부터
            on = np.flatnonzero(mask[y])
            left, right = on[on < 160], on[on > 160]
            if len(left) and len(right) and left[-1] > 3 and right[0] < 316:
                ys.append(y)
                widths.append(right[0] - left[-1])
        for n in range(len(ys), 11, -3):       # 멀리 코너가 보이면 그 부분은 빼고 맞춘다
            slope, start = np.polyfit(ys[:n], widths[:n], 1)
            if slope > 0.5 and np.abs(np.polyval([slope, start], ys[:n]) - widths[:n]).max() < 3:
                break
        else:
            return
        y = -start / slope
        if 0 < y < 95:
            self.horizon += (y - self.horizon) * 0.2
            self.half += (slope * CAMERA_HEIGHT / 2 - self.half) * 0.2

    def split(self, mask, value):
        """이어진 선마다 왼쪽 선인지 오른쪽 선인지 정한다. 방금 전까지 보던 선과 겹치면 그쪽,
        처음 보는 선이면 검은 도로가 오른쪽에 있을 때 왼쪽 선. 건너편 차선의 선은 버린다"""
        sides = [np.zeros((0, 2)), np.zeros((0, 2))]
        dark = cv2.blur((value < ROAD_V + 30).astype(np.float32), (21, 3))
        dark = np.pad(dark, ((0, 0), (14, 14)), mode='edge')
        road_side = dark[:, 28:] - dark[:, :-28]          # + 면 도로가 선의 오른쪽
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 25), np.uint8))
        count, label, stats, _ = cv2.connectedComponentsWithStats(joined)
        for i in range(1, count):
            if max(stats[i, 2], stats[i, 3]) < 25:        # 짧은 얼룩은 버림
                continue
            ys, xs = np.nonzero((label == i) & (mask > 0))
            if len(ys) < 15:
                continue
            points = self.to_floor(xs.astype(float), ys)
            sample = points[points[:, 1] < 40][::5]
            same = [0, 0]
            for side, old in enumerate(self.lines):
                if len(old) and len(sample):
                    same[side] = (((sample[:, None] - old[None]) ** 2).sum(axis=2).min(axis=1) < 9).mean()
            if max(same) > 0.3 and abs(same[0] - same[1]) > 0.2:
                side = int(same[1] > same[0])
            else:
                n = ys.argmax()                           # 로봇에서 선까지 가는 길에 흰 바닥이 있으면 건너편 선
                way = np.linspace(0.03, 0.93, 40)
                floor = value[(236 + (ys[n] - 236) * way).astype(int), (160 + (xs[n] - 160) * way).astype(int)] > 160
                if floor.mean() > 0.15:
                    continue
                end = ys > ys.max() - 25
                facing = road_side[ys[end], xs[end]].mean()
                if abs(facing) < 0.1:
                    facing = xs[end].mean() - xs[ys > ys.max() - 4].mean()
                side = 0 if facing > 0 else 1
            keep = road_side[ys, xs] * (1 if side == 0 else -1) > -0.45       # 섬 건너편으로 이어진 부분은 버림
            sides[side] = np.concatenate([sides[side], points[keep]])
        return sides

    @staticmethod
    def nearest(spots, line):
        """점마다 선까지의 거리, 선에 수직인 방향, 선 위의 가까운 자리, 정말 선의 '옆'인지"""
        far = ((spots[:, None] - line[None]) ** 2).sum(axis=2)
        order = np.argpartition(far, min(14, len(line) - 1), axis=1)[:, :14]
        middle = line[order].mean(axis=1)
        c = line[order] - middle[:, None]
        tilt = 0.5 * np.arctan2(2 * (c[..., 0] * c[..., 1]).sum(axis=1), (c[..., 0] ** 2 - c[..., 1] ** 2).sum(axis=1))
        n = np.stack([-np.sin(tilt), np.cos(tilt)], axis=1)
        gap = np.sqrt(far.min(axis=1))
        to = line[far.argmin(axis=1)] - spots
        beside = np.abs((to * n).sum(axis=1)) > 0.8 * gap          # 끊긴 선의 끝점까지 비스듬히 잰 거리는 False
        return gap, n, middle, beside | (gap < 3)

    def match(self, seen):
        """바퀴 계산에는 오차가 쌓이므로, 지금 보이는 선에 겹치도록 기억한 선 전체를 조금 밀고 돌린다"""
        rows, errors = [], []
        for new, old in zip(seen, self.lines):
            new = new[new[:, 1] < 45]
            if len(new) < 10 or len(old) < 10:
                continue
            new = new[::max(1, len(new) // 50)]
            gap, n, middle, _ = self.nearest(new, old)
            ok = gap < 4
            rows.extend(np.column_stack([n, (n[:, 0] * middle[:, 1] - n[:, 1] * middle[:, 0]) / 15])[ok])
            errors.extend(((new - middle) * n).sum(axis=1)[ok])
        if len(rows) < 10:
            return
        a, e = np.array(rows), np.array(errors)
        w = 1 / (1 + (e / 1.0) ** 2)
        dx, dz, spin = np.linalg.solve((a * w[:, None]).T @ a + np.diag([1.0, 1.0, 1.0]) * 3, (a * w[:, None]).T @ e)
        spin /= 15
        self.lines = [np.stack([p[:, 0] + dx + spin * p[:, 1], p[:, 1] + dz - spin * p[:, 0]], axis=1) for p in self.lines]

    def process(self, image, wheels=(0, 0), now=None, still=False):
        """(각도, 마스크)를 돌려주고 image에 표시한다. 각도 +는 오른쪽, 못 찾으면 None"""
        now = time.monotonic() if now is None else now
        dt = 0.0 if self.time is None else min(now - self.time, 0.3)
        self.time = now
        # 1. 바퀴가 움직인 만큼 기억한 선을 옮긴다
        self.sent.append((now, *wheels))
        while self.sent and self.sent[0][0] <= now - LAG:
            self.wheels = self.sent.popleft()[1:]
        self.lines = [self.moved(p, *self.wheels, dt) for p in self.lines]

        # 2. 지금 화면에서 노란 선을 찾는다
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
        road = cv2.morphologyEx((hsv[:, :, 2] < ROAD_V).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 5), np.uint8))
        mask = yellow & (cv2.dilate(road, np.ones((9, 15), np.uint8)) * 255)
        top = int(self.horizon + CAMERA_HEIGHT * FOCAL / SEE)
        mask[:max(top, 0)] = 0
        if still:
            self.calibrate(mask)
        seen = self.split(mask, hsv[:, :, 2])
        image[mask > 0] = (0, 255, 0)             # 초록: 인식한 노란 선

        if not still:
            self.match(seen)

        # 3. 화면에 보이는 자리는 새로 본 선으로 바꾸고, 안 보이는 자리(카메라 밑, 옆)는 기억을 남긴다
        for side in (0, 1):
            old = self.lines[side]
            if still:
                old = old[:0]
                near = seen[side][seen[side][:, 1] < 35] if len(seen[side]) else old
                if len(near) > 15 and np.ptp(near[:, 1]) > 3:       # 출발 전: 보이는 선을 뒤로 곧게 이어 둠
                    a, b = np.polyfit(near[:, 1], near[:, 0], 1)
                    z = np.arange(-15, near[:, 1].min(), 0.7)
                    old = np.stack([a * z + b, z], axis=1)
            elif len(old):
                z = old[:, 1] - CAMERA_AHEAD
                with np.errstate(divide='ignore', invalid='ignore'):
                    y = self.horizon + CAMERA_HEIGHT * FOCAL / z
                    x = 160 + FOCAL * old[:, 0] / z
                visible = (z > 1) & (y < 238) & (x > 2) & (x < 317)
                old = old[~visible & (np.abs(old[:, 0]) < 45) & (old[:, 1] > -15)]
            both = np.concatenate([old, seen[side]])
            _, keep = np.unique(np.round(both / 0.7).astype(int), axis=0, return_index=True)
            self.lines[side] = both[keep]
        if len(seen[0]) + len(seen[1]) < 15:
            return None, mask

        # 4. 명령이 바퀴에 나타날 때의 위치에서, 앞쪽 원 위의 도로 가운데를 찾는다
        lines, start = self.lines, now
        ahead = list(self.sent)
        for i, (t, left, right) in enumerate(ahead):
            end = ahead[i + 1][0] if i + 1 < len(ahead) else now + 0.03
            lines = [self.moved(p, left, right, end - t) for p in lines]
        turn = np.radians(np.arange(-85, 86, 2.5))
        spot = np.stack([np.sin(turn), np.cos(turn)], axis=1) * AIM
        spot[:, 1] -= setting['late']
        gap = []
        for p in lines:
            if len(p) < 15:
                gap.append(np.full(len(spot), 99.0))
                continue
            d, _, _, beside = self.nearest(spot, p)
            gap.append(np.where(beside, d, 99.0))
        both = gap[0] + gap[1] < WIDE * self.half                    # 양쪽 선이 다 믿을 만하면 그 가운데
        off = np.where(both, (gap[0] - gap[1]) / 2,                  # + 는 가운데보다 오른쪽
                       np.where(gap[0] < gap[1], gap[0] - self.half, self.half - gap[1]))
        close = np.minimum(gap[0], gap[1]) < 1.8 * self.half
        cross = np.flatnonzero((off[:-1] <= 0) & (off[1:] > 0) & close[:-1] & close[1:] & (off[1:] - off[:-1] < 4))
        if len(cross):
            i = cross[np.abs(turn[cross] - self.aim).argmin()]
            want = float(turn[i] + (turn[i + 1] - turn[i]) * -off[i] / (off[i + 1] - off[i]))
            step = math.radians(SWING) * dt                         # 방향이 갑자기 튀지 않게
            self.aim += max(-step, min(step, want - self.aim))
        angle = math.degrees(self.aim)

        self.draw(image)
        cv2.putText(image, f'angle: {angle:.1f} deg', (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return angle, mask

    def draw(self, image):
        """오른쪽 위 작은 지도: 노랑·주황 = 기억한 왼쪽·오른쪽 선, 핑크 = 향하는 곳, 흰색 = 바퀴 축"""
        size, scale = 100, 1.5
        box = image[4:4 + size, 316 - size:316]
        box[:] = box // 3
        for points, color in zip(self.lines, ((0, 255, 255), (0, 140, 255))):
            x = (size / 2 + points[:, 0] * scale).astype(int)
            y = (size - 25 - points[:, 1] * scale).astype(int)
            ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
            box[y[ok], x[ok]] = color
        tip = (int(size / 2 + math.sin(self.aim) * AIM * scale), int(size - 25 - math.cos(self.aim) * AIM * scale))
        cv2.line(box, (size // 2, size - 25), tip, (255, 0, 255), 2)
        cv2.circle(box, (size // 2, size - 25), 2, (255, 255, 255), -1)


# ---------------- 주행 설정값 (브라우저 버튼으로 바꿀 수 있음) ----------------
setting = {
    'speed': 40,    # 직선 속도
    'kp': 1.0,      # 꺾는 세기. 흔들리면 줄이고, 코너에서 덜 돌면 키움
    'late': 0,      # 코너에서 이만큼(cm) 더 가서 꺾음. 음수면 더 일찍
    'lost': 0.6,    # 노란 선이 이 시간(초) 이상 안 보이면 정지
}
CORNER = 0.75       # 코너에서 줄이는 속도 비율


class Steering:
    def __init__(self):
        self.last = (0, 0)
        self.lost = 0.0

    def update(self, angle, dt):
        """각도로 (왼쪽 속도, 오른쪽 속도)를 정한다. 정지해야 하면 (0, 0)"""
        if angle is None:
            self.lost += dt
            return (0, 0) if self.lost > setting['lost'] else self.last     # 잠깐 안 보이면 가던 그대로
        self.lost = 0.0
        bend = 2 * math.sin(math.radians(angle)) / AIM * setting['kp']      # 1 / 회전 반지름(cm)
        turn = max(-0.95, min(0.95, bend * WHEEL_GAP / 2))
        speed = setting['speed'] * (1 - (1 - CORNER) * min(1.0, abs(turn) / 0.4))
        self.last = (round(speed * (1 + turn)), round(speed * (1 - turn)))
        return self.last


# ---------------- 실행 설정값 ----------------
HOME = os.path.expanduser('~')
PORT = 8000
# 남아 있는 모터 노드를 먼저 끄고 새로 켠다
MOTOR = f'pkill -INT -f "my_motor/[d]rive_node"; sleep 2; source {HOME}/Documents/03_ROS2_EX/install/setup.bash && ros2 run my_motor drive_node 2>&1 | (trap "" INT; grep --line-buffered -v 왼쪽)'
PAGE_TIMEOUT = 5.0    # 브라우저 연결이 이 시간(초) 이상 끊기면 정지

state = {'run': False, 'text': '정지', 'jpg': None, 'page_time': 0.0}
history = deque(maxlen=1200)   # 주행 기록 (시간, 각도, 왼쪽, 오른쪽), 약 60초
film = deque(maxlen=24)        # 최근 장면, 출발 중에만 0.25초마다 저장

PAGE = '''<!doctype html><meta charset=utf-8><title>차선 주행</title>
<style>body{font-family:sans-serif;text-align:center;background:#222;color:#fff}
img{width:640px;max-width:95%}button{font-size:32px;padding:16px 48px;margin:12px;border:0;border-radius:12px;color:#fff}
#g{background:#2a8f3c}#s{background:#c0392b}a{color:#9cf;margin:12px}.p{background:#555;padding:16px 28px}</style>
<h2 id=t>연결 중</h2><img id=v><br><button id=g>출발</button><button id=s>정지</button>
<br><button class=p id=m>속도 -</button><button class=p id=p>속도 +</button>
<button class=p id=a>조향 -</button><button class=p id=b>조향 +</button>
<br><button class=p id=i>더 일찍 꺾기</button><button class=p id=o>더 늦게 꺾기</button>
<p><a href=/film target=_blank>최근 장면</a> <a href=/log target=_blank>주행 기록</a>
<script>
const post=p=>fetch(p,{method:'POST',headers:{'X-Lane':'1'}});
document.getElementById('g').onclick=()=>post('/go');
document.getElementById('s').onclick=()=>post('/stop');
document.getElementById('m').onclick=()=>post('/slower');
document.getElementById('p').onclick=()=>post('/faster');
document.getElementById('a').onclick=()=>post('/softer');
document.getElementById('b').onclick=()=>post('/harder');
document.getElementById('i').onclick=()=>post('/inside');
document.getElementById('o').onclick=()=>post('/outside');
const t=document.getElementById('t'),v=document.getElementById('v');
const alive=async()=>{const c=new AbortController(),k=setTimeout(()=>c.abort(),1500);
try{const r=await fetch('/alive',{method:'POST',headers:{'X-Lane':'1'},signal:c.signal});t.textContent=await r.text()}
catch(e){t.textContent='연결이 느림'}clearTimeout(k);setTimeout(alive,300)};alive();
let shown=0;const show=()=>{shown=Date.now();v.src='/jpg?'+shown};
v.onload=()=>setTimeout(show,250);setInterval(()=>{if(Date.now()-shown>4000)show()},1000);show();
</script>'''


def contact_sheet():
    shots = [cv2.imdecode(np.frombuffer(j, np.uint8), 1) for j in list(film)]
    shots += [np.zeros((240, 320, 3), np.uint8)] * (24 - len(shots))
    return np.vstack([np.hstack(shots[i:i + 6]) for i in range(0, 24, 6)])


class Web(BaseHTTPRequestHandler):
    def reply(self, body, kind, code=200):
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith('/jpg'):
            jpg = state['jpg']
            self.reply(jpg or b'', 'image/jpeg', 200 if jpg else 503)
        elif self.path == '/film':
            sheet = contact_sheet()
            self.reply(cv2.imencode('.jpg', sheet)[1].tobytes(), 'image/jpeg')
        elif self.path == '/log':
            text = '\n'.join(' '.join(map(str, row)) for row in list(history))
            self.reply(text.encode(), 'text/plain; charset=utf-8')
        else:
            self.reply(PAGE.encode(), 'text/html; charset=utf-8')

    def do_POST(self):
        if self.headers.get('X-Lane') != '1':
            return self.reply(b'', 'text/plain', 403)
        state['page_time'] = time.monotonic()
        if self.path == '/go':
            state['run'] = True
        elif self.path == '/stop':
            state['run'] = False
            state['text'] = '정지'
        elif self.path == '/slower':
            setting['speed'] = max(15, setting['speed'] - 5)
        elif self.path == '/faster':
            setting['speed'] = min(80, setting['speed'] + 5)
        elif self.path == '/softer':
            setting['kp'] = max(0.5, round(setting['kp'] - 0.1, 2))
        elif self.path == '/harder':
            setting['kp'] = min(2.0, round(setting['kp'] + 0.1, 2))
        elif self.path == '/inside':
            setting['late'] = max(-10, setting['late'] - 1)
        elif self.path == '/outside':
            setting['late'] = min(15, setting['late'] + 1)
        self.reply(f"[속도 {setting['speed']} / 조향 {setting['kp']} / 늦게 {setting['late']}cm] {state['text']}".encode(), 'text/plain; charset=utf-8')

    def log_message(self, *args):
        pass


def drive(camera, send):
    finder, steering = LaneFinder(), Steering()
    moving, last, last_jpg, last_film = False, time.monotonic(), 0.0, 0.0
    wheels = (0, 0)

    def stop(reason):
        state['run'] = False
        state['text'] = '정지: ' + reason
        print(state['text'], flush=True)

    while True:
        ok, image = camera.read()
        if not ok:
            raise SystemExit('카메라에서 사진을 받지 못했습니다.')
        image = cv2.resize(image, (320, 240))
        angle, _ = finder.process(image, wheels, time.monotonic(), still=not moving)
        now = time.monotonic()
        if now - last_jpg > 0.2:
            state['jpg'] = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 45])[1].tobytes()
            last_jpg = now
            if moving and now - last_film > 0.25:
                film.append(state['jpg'])
                last_film = now
        if now - last < 0.045:
            continue
        dt, last = now - last, now

        if state['run'] and now - state['page_time'] > PAGE_TIMEOUT:
            stop('브라우저 연결 끊김')
        if state['run'] and not moving:            # 출발
            if angle is None:
                stop('노란 선이 안 보임')
            else:
                steering, moving = Steering(), True
                print('출발', flush=True)
        if state['run']:
            left, right = steering.update(angle, dt)
            if (left, right) == (0, 0):
                stop('노란 선을 놓침')
            else:
                state['text'] = f'주행 중  왼쪽 {left}  오른쪽 {right}'
                send(left, right)
                wheels = (left, right)
                history.append((round(now, 2), 'X' if angle is None else round(angle, 1), left, right))
        if moving and not state['run']:            # 정지
            moving, wheels = False, (0, 0)
            send(0, 0)


def main():
    camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        raise SystemExit('카메라를 열 수 없습니다. 다른 카메라 프로그램을 끄세요.')
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Web)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    rclpy.init()
    node = rclpy.create_node('lane_drive')
    publisher = node.create_publisher(Int32MultiArray, 'motor_ctrl', 10)

    def send(left, right):
        publisher.publish(Int32MultiArray(data=[int(left), int(right)]))

    motor = subprocess.Popen(['bash', '-c', MOTOR], start_new_session=True)
    print(f'브라우저에서 열기: http://localhost:{PORT}', flush=True)
    try:
        drive(camera, send)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            send(0, 0)
        os.killpg(motor.pid, signal.SIGINT)        # 모터 노드도 정지하고 끝냄
        try:
            motor.wait(5)
        except subprocess.TimeoutExpired:
            os.killpg(motor.pid, signal.SIGTERM)
        camera.release()
        if film:                                   # 꺼도 마지막 장면은 바탕화면에 남김
            cv2.imwrite(HOME + '/Desktop/last_drive.jpg', contact_sheet())


if __name__ == '__main__':
    main()
