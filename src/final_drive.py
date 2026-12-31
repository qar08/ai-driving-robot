# 최종 과제: 노란 선 사이를 달리다가 바닥의 마커로 왼쪽/오른쪽을 정하고, STOP 표지판 앞에서 멈춘다
# VS Code에서 실행(▶)하고 브라우저로 http://localhost:8000 을 연다
# 바퀴가 실제로 굴러간 거리는 모터 안의 회전 각도(엔코더)로 잰다. 끝내기: 터미널에서 Ctrl+C
import math
import os
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from HandsON_BuildHat_API import Motor, MotorPair

# ---------------- 로봇 치수 (cm, 자로 재서 넣으면 정확해짐) ----------------
CAMERA_HEIGHT = 11.9   # 바닥에서 렌즈까지 높이
WHEEL_GAP = 16.0       # 왼쪽 바퀴와 오른쪽 바퀴 가운데 사이 거리
CAMERA_AHEAD = 13.0    # 바퀴 축에서 렌즈까지 앞으로 나온 거리
WHEEL_SIZE = 8.8       # 바퀴 지름
TOP_SPEED = 32.0       # 명령 100일 때 1초에 가는 거리 (대략이면 됨. 모자라거나 넘치면 바퀴를 재서 맞춤)
CAMERA_LAG = 0.08      # 사진이 찍힌 뒤 프로그램에 들어오기까지 걸리는 시간(초)
MOTOR_LAG = 0.10       # 명령한 뒤 바퀴 속도가 바뀌기까지 걸리는 시간(초)
PUSH = 5               # 바퀴가 1cm 덜 굴러갔을 때 더하는 힘
BOOST = 45             # 바퀴가 턱에 걸려 서 있을 때 더 주는 힘의 최대. 걸린 채 못 가면 키움
LEFT_PORT, RIGHT_PORT = 'F', 'E'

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
FORK = 2.4             # 방향이 정해진 뒤에는 이 배수보다 넓으면 갈림길로 보고 한쪽 선만 따라감
BLIND = 1.5            # 선이 안 보여도 기억만으로 달리는 시간(초)
SWING = 200            # 향하는 방향이 1초에 바뀔 수 있는 최대 각도
AIM = 16.0             # 바퀴 축에서 이만큼 앞의 도로 가운데를 향해 감 (cm). 흔들리면 키움

# ---------------- 마커와 STOP 표지판 (바닥에 붙인 것) ----------------
# (마커 종류, 번호, 방향). 왼쪽과 오른쪽이 반대면 'left'와 'right'를 서로 바꾼다
MARKERS = [(cv2.aruco.DICT_4X4_250, 100, 'left'), (cv2.aruco.DICT_7X7_250, 200, 'right')]
WRONG_CELLS = {100: 1, 200: 9}         # 흐려서 이만큼의 칸을 잘못 읽어도 인정 (4x4는 16칸, 7x7은 49칸)
KOREAN = {'left': '왼쪽', 'right': '오른쪽', None: '아직 없음'}
STOP_AREA = (3, 30)    # 표지판 빨간 부분의 넓이 (제곱cm)


def to_floor(x, y, horizon):
    """사진(320x240)의 점 -> 바닥 위치 (x 오른쪽, z 렌즈 앞, cm). 카메라가 아래로 기운 만큼 고려"""
    tilt = math.atan2(120 - horizon, FOCAL)
    v = (y - 120) / FOCAL
    depth = CAMERA_HEIGHT / (math.sin(tilt) + v * math.cos(tilt))
    return (x - 160) / FOCAL * depth, (math.cos(tilt) - v * math.sin(tilt)) * depth


def to_image(x, z, horizon):
    """바닥 위치 -> 사진의 점"""
    tilt = math.atan2(120 - horizon, FOCAL)
    depth = z * math.cos(tilt) + CAMERA_HEIGHT * math.sin(tilt)
    return 160 + FOCAL * x / depth, 120 + FOCAL * (CAMERA_HEIGHT * math.cos(tilt) - z * math.sin(tilt)) / depth


class SignReader:
    """바닥을 위에서 내려다본 모양으로 편 다음 마커와 빨간 STOP 표지판을 찾는다"""
    SCALE, SIDE, NEAR, FAR = 16, 28, 12, 45          # 1cm의 픽셀 수, 좌우 범위(cm), 앞쪽 범위(cm)

    def __init__(self):
        self.dictionaries = []
        for kind, number, _ in MARKERS:                           # 쓰는 마커 하나씩만 찾는다
            d = cv2.aruco.getPredefinedDictionary(kind)
            d.bytesList = d.bytesList[number:number + 1].copy()
            d.maxCorrectionBits = WRONG_CELLS[number]
            self.dictionaries.append(d)
        self.new = hasattr(cv2.aruco, 'ArucoDetector')            # OpenCV 버전에 따라 쓰는 법이 다름
        self.options = cv2.aruco.DetectorParameters() if self.new else cv2.aruco.DetectorParameters_create()
        self.options.errorCorrectionRate = 1.0
        self.options.maxErroneousBitsInBorderRate = 0.5
        self.options.perspectiveRemovePixelPerCell = 8
        if self.new:
            self.detectors = [cv2.aruco.ArucoDetector(d, self.options) for d in self.dictionaries]
        self.red = 0
        self.gap = 99.0

    def top_view(self, image, horizon):
        s, f = self.SCALE, image.shape[1] / 320
        floor = [(-self.SIDE, self.FAR), (self.SIDE, self.FAR), (self.SIDE, self.NEAR), (-self.SIDE, self.NEAR)]
        source = np.float32([to_image(x, z, horizon) for x, z in floor]) * f
        width, height = 2 * self.SIDE * s, (self.FAR - self.NEAR) * s
        target = np.float32([(0, 0), (width, 0), (width, height), (0, height)])
        return cv2.warpPerspective(image, cv2.getPerspectiveTransform(source, target), (width, height))

    def strong_red(self, top):
        """선명하게 빨간 덩어리"""
        hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (0, 100, 70), (8, 255, 255)) | cv2.inRange(hsv, (172, 100, 70), (180, 255, 255))
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        _, _, stats, center = cv2.connectedComponentsWithStats(red)
        area = stats[1:, 4] / self.SCALE ** 2
        return list(center[1:][(area > STOP_AREA[0]) & (area < STOP_AREA[1])])

    def paper(self, top):
        """조명 때문에 빨강이 연분홍으로 보일 때: 검은 도로 위에 놓인, 붉은 기가 도는 종이"""
        bright = (top.max(axis=2) > ROAD_V).astype(np.uint8)
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        channel = cv2.blur(top, (5, 5)).astype(np.int16)
        blue, green, red = channel[:, :, 0], channel[:, :, 1], channel[:, :, 2]
        tint = (red - np.maximum(blue, green) > 11) & (green - blue < 20)     # 노란색은 초록이 파랑보다 훨씬 큼
        _, label, stats, center = cv2.connectedComponentsWithStats(bright)
        found = []
        for i in range(1, len(stats)):
            x, y, w, h, area = stats[i]
            if not 6 < area / self.SCALE ** 2 < 70 or max(w, h) > 13 * self.SCALE:
                continue
            if x == 0 or x + w == top.shape[1] or y == 0:                  # 화면 밖으로 이어진 바닥은 제외
                continue
            if area < 0.4 * w * h or min(w, h) < 2 * self.SCALE:             # 길쭉한 선은 제외
                continue
            if tint[y:y + h, x:x + w][label[y:y + h, x:x + w] == i].mean() > 0.2:
                found.append(center[i])
        return found

    def read_marker(self, image, top, horizon):
        """사진 그대로와, 위에서 본 모양으로 편 것 둘 다에서 찾는다"""
        for flat, picture in ((False, image), (True, top)):
            gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
            for i, (_, _, side) in enumerate(MARKERS):
                if self.new:
                    corners, ids, _ = self.detectors[i].detectMarkers(gray)
                else:
                    corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionaries[i], parameters=self.options)
                for spot in corners if ids is not None else []:
                    spot = spot.reshape(-1, 2)
                    if flat:
                        x, z = spot[:, 0] / self.SCALE - self.SIDE, self.FAR - spot[:, 1] / self.SCALE
                    else:
                        spot = spot * 320 / image.shape[1]
                        if spot[:, 1].min() < horizon + 25:
                            continue
                        x, z = to_floor(spot[:, 0], spot[:, 1], horizon)
                    size = cv2.contourArea(np.stack([x, z], axis=1).astype(np.float32)) ** 0.5
                    if 2.5 < size < 8 and abs(x.mean()) < 14 and z.mean() < 45:      # 바닥에 놓인 크기로 확인
                        self.gap = z.mean()                                          # 마커까지의 거리(cm)
                        return side
        return None

    def read(self, image, horizon, look=True):
        """(방향, 표지판들의 바닥 위치). 표지판은 두 번 연속 보여야 인정한다"""
        top = self.top_view(image, horizon)
        direction = self.read_marker(image, top, horizon) if look else None
        found = [p for mask in (self.strong_red(top), self.paper(top)) for p in mask]
        good = np.array(found[:3]).reshape(-1, 2)
        self.red = self.red + 1 if len(good) else 0
        if self.red < 2:
            good = good[:0]
        return direction, np.stack([good[:, 0] / self.SCALE - self.SIDE,
                                    self.FAR - good[:, 1] / self.SCALE + CAMERA_AHEAD], axis=1)


class LaneFinder:
    """양쪽 노란 선을 바닥 좌표(cm, 바퀴 축이 원점, x 오른쪽, z 앞)로 바꿔 기억해 두고,
    바퀴가 지나갈 자리의 도로 가운데를 찾는다. 카메라 바로 밑은 안 보이므로 지나온 선을 기억해서 쓴다"""

    def __init__(self):
        self.horizon = HORIZON
        self.half = 11.7                     # 도로 폭의 절반 (출발 전에 스스로 맞춤)
        self.lines = [np.zeros((0, 2)), np.zeros((0, 2))]     # 기억한 [왼쪽 선, 오른쪽 선]
        self.travel = deque(maxlen=60)       # 바퀴가 굴러간 거리 기록 (시각, 왼쪽 cm, 오른쪽 cm)
        self.time = None
        self.seen_time = 0.0
        self.aim = 0.0
        self.choice = None                   # 마커로 정한 방향 'left' / 'right'
        self.turned = 0.0                    # 방향을 정한 뒤 돈 각도 (라디안)
        self.signs = np.zeros((0, 2))        # 기억한 STOP 표지판 위치. 옆길에 보인 것도 기억함

    def to_floor(self, x, y):
        x, z = to_floor(x, y, self.horizon)
        return np.stack([x, z + CAMERA_AHEAD], axis=1)

    @staticmethod
    def moved(points, left, right):
        """왼쪽, 오른쪽 바퀴가 이만큼(cm) 굴렀을 때, 로봇에서 본 점들의 새 위치"""
        go, turn = (left + right) / 2, (left - right) / WHEEL_GAP            # 회전은 + 오른쪽
        c, s = math.cos(turn), math.sin(turn)
        x, z = points[:, 0] - go * math.sin(turn / 2), points[:, 1] - go * math.cos(turn / 2)
        return np.stack([x * c - z * s, x * s + z * c], axis=1)

    def rolled(self, start, end):
        """start부터 end까지 두 바퀴가 굴러간 거리(cm)"""
        t, left, right = np.array(self.travel).T
        return np.interp(end, t, left) - np.interp(start, t, left), np.interp(end, t, right) - np.interp(start, t, right)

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
            tilt = math.atan2(120 - self.horizon, FOCAL)
            self.half += (slope * CAMERA_HEIGHT / math.cos(tilt) / 2 - self.half) * 0.2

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

    def remember_signs(self, seen, still):
        old = self.signs[:0] if still else self.signs[(np.abs(self.signs[:, 0]) < 60) & (np.abs(self.signs[:, 1]) < 60)]
        for p in seen:                       # 다시 보인 표지판은 새 위치로 바꾼다
            old = old[((old - p) ** 2).sum(axis=1) > 64]
        self.signs = np.concatenate([old, seen])

    def sign_gap(self):
        """정면에 있는 표지판까지의 거리(렌즈에서, cm). 없으면 None"""
        x, z = self.signs[:, 0], self.signs[:, 1]
        front = z[(np.abs(x) < 9) & (z > 0)]
        return front.min() - CAMERA_AHEAD if len(front) else None

    def my_wall(self, lines, side):
        """정한 방향 쪽 바퀴 옆에서 끊기지 않고 이어진 선과, 나머지 선으로 나눈다. [왼쪽, 오른쪽]"""
        points = np.concatenate(lines)
        sign = -1 if side == 'left' else 1
        beside = np.flatnonzero((points[:, 0] * sign > 2) & (np.abs(points[:, 1]) < 10))
        if len(beside) < 5:
            return None
        cell = np.clip(np.round(points + 70).astype(int), 0, 139)              # 1cm 칸 지도
        grid = np.zeros((140, 140), np.uint8)
        grid[cell[:, 1], cell[:, 0]] = 1
        _, label = cv2.connectedComponents(cv2.dilate(grid, np.ones((5, 5), np.uint8)))
        group = label[cell[:, 1], cell[:, 0]]
        mine = group == group[beside[(points[beside] ** 2).sum(axis=1).argmin()]]
        walls = [points[mine], points[~mine]]
        return walls if side == 'left' else walls[::-1]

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
        *self.lines, self.signs = [np.stack([p[:, 0] + dx + spin * p[:, 1], p[:, 1] + dz - spin * p[:, 0]], axis=1)
                                   for p in (*self.lines, self.signs)]

    def process(self, image, travel=(0.0, 0.0), now=None, still=False):
        """(각도, 마스크)를 돌려주고 image에 표시한다. 각도 +는 오른쪽, 못 찾으면 None"""
        now = time.monotonic() if now is None else now
        self.travel.append((now, *travel))
        before = now if self.time is None else self.time
        dt, self.time = min(now - before, 0.3), now
        # 1. 지난 사진 뒤로 바퀴가 실제로 굴러간 만큼 기억한 선과 표지판을 옮긴다
        step = self.rolled(before - CAMERA_LAG, now - CAMERA_LAG)
        self.lines = [self.moved(p, *step) for p in self.lines]
        self.signs = self.moved(self.signs, *step)
        self.turned = self.turned + (step[0] - step[1]) / WHEEL_GAP if self.choice else 0.0

        # 2. 지금 화면에서 노란 선을 찾는다
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
        road = cv2.morphologyEx((hsv[:, :, 2] < ROAD_V).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 5), np.uint8))
        mask = yellow & (cv2.dilate(road, np.ones((9, 15), np.uint8)) * 255)
        top = int(to_image(0, SEE, self.horizon)[1])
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
                    x, y = to_image(old[:, 0], z, self.horizon)
                visible = (z > 1) & (y < 238) & (x > 2) & (x < 317)
                old = old[~visible & (np.abs(old[:, 0]) < 45) & (old[:, 1] > -15)]
            both = np.concatenate([old, seen[side]])
            _, keep = np.unique(np.round(both / 0.7).astype(int), axis=0, return_index=True)
            self.lines[side] = both[keep]
        if len(seen[0]) + len(seen[1]) >= 15:
            self.seen_time = now
        elif still or now - self.seen_time > BLIND:           # 코너에서 잠깐 안 보일 때는 기억한 선으로 감
            return None, mask

        # 4. 지금 정한 명령이 바퀴에 나타날 때의 위치에서, 앞쪽 원 위의 도로 가운데를 찾는다
        late, recent = self.rolled(now - CAMERA_LAG, now), self.rolled(now - 0.15, now)
        soon = [a + b * MOTOR_LAG / 0.15 for a, b in zip(late, recent)]
        lines = [self.moved(p, *soon) for p in self.lines]
        turn = np.radians(np.arange(-85, 86, 2.5))
        spot = np.stack([np.sin(turn), np.cos(turn)], axis=1) * AIM
        spot[:, 1] -= setting['late']
        # 갈림길에서는 정한 쪽 선을, 다 꺾은 뒤에는 꺾는 내내 보였던 바깥쪽 선을 따라간다
        done = abs(self.turned) > math.radians(60)
        side = {'left': 'right', 'right': 'left'}[self.choice] if done and self.choice else self.choice
        chosen = self.my_wall(lines, side) if side else None
        gap = []
        for p in chosen or lines:
            if len(p) < 15:
                gap.append(np.full(len(spot), 99.0))
                continue
            d, _, _, beside = self.nearest(spot, p)
            gap.append(np.where(beside, d, 99.0))
        # 양쪽 선이 다 믿을 만하면 그 가운데. 방향을 정한 뒤 길이 넓어지면(갈림길) 그쪽 선만 따라감
        both = gap[0] + gap[1] < (FORK if chosen else WIDE) * self.half
        if chosen and done:
            both = np.zeros(len(spot), bool)
        left = side == 'left' if chosen else gap[0] < gap[1]
        off = np.where(both, (gap[0] - gap[1]) / 2,                  # + 는 가운데보다 오른쪽
                       np.where(left, gap[0] - self.half, self.half - gap[1]))
        off = off + setting['shift']                               # 도로 가운데보다 이만큼 왼쪽으로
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
        for x, z in self.signs:                                      # 빨간 점 = 기억한 STOP 표지판
            cv2.circle(box, (int(size / 2 + x * scale), int(size - 25 - z * scale)), 4, (0, 0, 255), -1)


# ---------------- 주행 설정값 (브라우저 버튼으로 바꿀 수 있음) ----------------
setting = {
    'speed': 40,    # 직선 속도
    'kp': 1.0,      # 꺾는 세기. 흔들리면 줄이고, 코너에서 덜 돌면 키움
    'late': 0,      # 코너에서 이만큼(cm) 더 가서 꺾음. 음수면 더 일찍
    'shift': 0,     # 도로 가운데보다 이만큼(cm) 왼쪽으로 달림. 음수면 오른쪽
    'gap': 9,       # 카메라 렌즈에서 STOP 표지판 가운데까지 이만큼(cm) 남았을 때 정지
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
PAGE_TIMEOUT = 5.0    # 브라우저 연결이 이 시간(초) 이상 끊기면 정지



class Wheels(threading.Thread):
    """모터에 명령하고 회전 각도를 읽는다. 명령한 만큼 굴러가지 않은 바퀴는 힘을 더 준다"""

    def __init__(self):
        super().__init__(daemon=True)
        for _ in range(20):                                  # 모터 인식이 늦을 수 있어 다시 확인
            try:
                self.pair, self.motors = MotorPair(LEFT_PORT, RIGHT_PORT), (Motor(LEFT_PORT), Motor(RIGHT_PORT))
                break
            except Exception as e:
                print('모터 기다리는 중...', e, flush=True)
                time.sleep(0.5)
        else:
            raise SystemExit('모터를 찾지 못했습니다. 빌드햇 전원과 F, E 포트를 확인하세요.')
        self.want, self.want_time = (0, 0), 0.0
        self.travel = (0.0, 0.0)                             # 굴러간 거리 (왼쪽 cm, 오른쪽 cm)
        self.alive, self.error, self.power = True, None, (0, 0)
        self.last, self.time, self.owed = None, time.monotonic(), [0.0, 0.0]
        self.idle, self.boost = [0.0, 0.0], [0.0, 0.0]       # 바퀴가 멈춰 있던 시간(초), 더 주는 힘

    def send(self, left, right):
        self.want, self.want_time = (left, right), time.monotonic()

    def measure(self):
        for _ in range(3):
            try:                                             # 왼쪽 모터는 반대로 달려 있음
                return (-self.motors[0].get_degrees_counted(), self.motors[1].get_degrees_counted())
            except IndexError:                               # 응답이 깨지면 다시 읽음
                continue
        return None

    def run(self):
        try:
            self.loop()
        except Exception as e:
            self.error = e
        finally:
            try:
                self.pair.stop()
            except Exception as e:
                self.error = self.error or e

    def loop(self):
        sent = (0, 0)
        while self.alive:
            time.sleep(0.01)
            power = self.control(self.measure(), time.monotonic())
            if power != sent:
                self.pair.stop() if power == (0, 0) else self.pair.start_tank(*power)
                sent = power

    def control(self, degrees, now):
        """읽은 회전 각도로 굴러간 거리를 더하고, 모터에 줄 힘 (왼쪽, 오른쪽)을 정한다"""
        dt, self.time = min(now - self.time, 0.2), now
        moved = [0.0, 0.0]
        if degrees is not None:
            if self.last is not None and max(abs(a - b) for a, b in zip(degrees, self.last)) < 200:     # 튄 값은 버림
                moved = [(a - b) / 360 * math.pi * WHEEL_SIZE for a, b in zip(degrees, self.last)]
                self.travel = (self.travel[0] + moved[0], self.travel[1] + moved[1])
            self.last = degrees
        want = self.want if now - self.want_time < 0.5 else (0, 0)            # 명령이 끊기면 정지
        if want == (0, 0):
            self.owed, self.power = [0.0, 0.0], (0, 0)
            self.idle, self.boost = [0.0, 0.0], [0.0, 0.0]
            return 0, 0
        power = []
        for i in (0, 1):                                                      # 덜 굴러간 만큼 힘을 조금 더하고, 더 굴러간 만큼 조금 뺌
            self.owed[i] += want[i] / 100 * TOP_SPEED * dt - moved[i]
            self.owed[i] = max(-1.0, min(2.0, self.owed[i]))                  # 많이 빼면 섰다 갔다 하므로 최대 5까지만
            self.idle[i] = 0.0 if moved[i] > 0.01 else self.idle[i] + dt      # 가야 하는데 서 있으면 움직일 때까지 힘을 키움
            if self.idle[i] > 0.2 and self.owed[i] > 0.5:
                self.boost[i] = min(BOOST, self.boost[i] + 100 * dt)
            elif self.idle[i] == 0:
                self.boost[i] = max(0.0, self.boost[i] - 150 * dt)
            goal, step = max(0, min(100, want[i] + PUSH * self.owed[i] + self.boost[i])), 250 * dt
            power.append(self.power[i] + max(-step, min(step, goal - self.power[i])) if self.power[i] else goal)
        self.power = tuple(power)
        return tuple(round(x) for x in power)


state = {'run': False, 'text': '정지', 'jpg': None, 'page_time': 0.0,
         'direction': None}
history = deque(maxlen=1200)   # 주행 기록 (시간, 각도, 왼쪽, 오른쪽, 굴러간 거리 cm 둘)
film = deque(maxlen=24)        # 최근 장면, 출발 중에만 0.25초마다 저장

PAGE = '''<!doctype html><meta charset=utf-8><title>최종 주행</title>
<style>body{font-family:sans-serif;text-align:center;background:#222;color:#fff}
img{width:640px;max-width:95%}button{font-size:32px;padding:16px 48px;margin:12px;border:0;border-radius:12px;color:#fff}
#g{background:#2a8f3c}#s{background:#c0392b}a{color:#9cf;margin:12px}.p{background:#555;padding:16px 28px}</style>
<h2 id=t>연결 중</h2><img id=v><br><button id=g>출발</button><button id=s>정지</button>
<br><button class=p id=m>속도 -</button><button class=p id=p>속도 +</button>
<button class=p id=a>조향 -</button><button class=p id=b>조향 +</button>
<br><button class=p id=i>더 일찍 꺾기</button><button class=p id=o>더 늦게 꺾기</button>
<br><button class=p id=x>더 앞에서 멈추기</button><button class=p id=y>더 가서 멈추기</button>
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
document.getElementById('x').onclick=()=>post('/farther');
document.getElementById('y').onclick=()=>post('/closer');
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
            state['direction'] = None              # 정지 버튼을 누르면 방향도 지움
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
        elif self.path == '/farther':
            setting['gap'] = min(25, setting['gap'] + 1)
        elif self.path == '/closer':
            setting['gap'] = max(0, setting['gap'] - 1)
        self.reply(f"[속도 {setting['speed']} / 조향 {setting['kp']} / 늦게 {setting['late']}cm / 정지 {setting['gap']}cm 앞] 방향 {KOREAN[state['direction']]} / {state['text']}".encode(), 'text/plain; charset=utf-8')

    def log_message(self, *args):
        pass


def drive(camera, wheels):
    finder, steering, signs = LaneFinder(), Steering(), SignReader()
    marker_at = 0.0
    passed = False                     # 이미 멈췄던 표지판 앞에서 다시 출발하면 그 표지판은 무시
    moving, last, last_jpg, last_film = False, time.monotonic(), 0.0, 0.0

    def stop(reason):
        state['run'] = False
        state['text'] = '정지: ' + reason
        print(state['text'], flush=True)

    while True:
        ok, image = camera.read()
        if not ok:
            raise SystemExit('카메라에서 사진을 받지 못했습니다.')
        direction, seen = signs.read(image, finder.horizon, look=state['direction'] is None or not moving)
        if direction and direction != state['direction']:
            state['direction'] = direction
            print('마커:', KOREAN[direction], flush=True)
        if direction:
            marker_at = sum(wheels.travel) / 2 + signs.gap       # 마커가 있는 곳까지 굴러갈 거리
        # 멀리서 읽어도, 마커 바로 앞에 왔을 때부터 그쪽 선을 따라간다
        if state['direction'] is None:
            finder.choice = None
        elif marker_at - sum(wheels.travel) / 2 < 20:
            finder.choice = state['direction']
        image = cv2.resize(image, (320, 240))
        angle, _ = finder.process(image, wheels.travel, time.monotonic(), still=not moving)
        now = time.monotonic()
        if wheels.error:
            raise SystemExit(f'모터 연결이 끊겼습니다: {wheels.error}')
        finder.remember_signs(seen, still=not moving)
        gap = finder.sign_gap()
        near = gap is not None and gap < setting['gap']
        if gap is not None:
            cv2.putText(image, f'STOP {gap:.0f} cm', (8, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if state['direction']:
            cv2.putText(image, state['direction'].upper(), (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        passed = passed and near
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
                state['direction'] = finder.choice = None        # 새로 출발하면 마커도 새로 읽음
                finder.turned = 0.0
                print('출발', flush=True)
        if state['run'] and moving and min(wheels.idle) > 4:       # 힘을 키워도 두 바퀴가 다 서 있음
            stop('바퀴가 걸림')
        if state['run'] and near and not passed:
            stop('STOP 표지판')
            passed = True
        if state['run']:
            left, right = steering.update(angle, dt)
            if (left, right) == (0, 0):
                stop('노란 선을 놓침')
            else:
                state['text'] = f'주행 중  왼쪽 {left}  오른쪽 {right}'
                wheels.send(left, right)
                history.append((round(now, 2), 'X' if angle is None else round(angle, 1), left, right,
                                *(round(x, 1) for x in wheels.travel)))
        if moving and not state['run']:            # 정지
            moving = False
            wheels.send(0, 0)


def main():
    camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        raise SystemExit('카메라를 열 수 없습니다. 다른 카메라 프로그램을 끄세요.')
    # 남아 있는 다른 모터 프로그램을 먼저 끈다
    subprocess.run(['pkill', '-INT', '-f', '[m]y_motor/drive_node|[m]y_mapping/wheel_node|[m]y_gyro/drive_node'])
    time.sleep(1.5)
    wheels = Wheels()
    print('모터 연결됨', flush=True)
    wheels.start()
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Web)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f'브라우저에서 열기: http://localhost:{PORT}', flush=True)
    try:
        drive(camera, wheels)
    except KeyboardInterrupt:
        pass
    finally:
        wheels.alive = False                       # 모터를 멈추고 끝냄
        wheels.join(3)
        camera.release()
        if film:                                   # 꺼도 마지막 장면은 바탕화면에 남김
            cv2.imwrite(HOME + '/Desktop/last_drive.jpg', contact_sheet())


if __name__ == '__main__':
    main()
