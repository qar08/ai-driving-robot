# 지도 노드: 자이로 각도와 바퀴 회전 각도로 위치를 계산해 웹 화면에 그린다
#   거리 = 바퀴가 돈 각도 / 360 x 3.14 x 바퀴지름
#   X += 거리 x sin(Yaw),  Y += 거리 x cos(Yaw)   (출발 방향이 위쪽, 오른쪽 회전이 +)
import csv
import json
import math
import os
import re
import signal
import socket
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, Int32MultiArray

WEB_PORT = 8003
SAVE_DIR = os.path.expanduser('~/Desktop')
PAGE_TIMEOUT = 2.0       # 웹 화면이 이 시간(초) 동안 끊기면 정지


OLLAMA = 'http://127.0.0.1:11434'
MAX_STEPS = 12           # 한 번에 실행할 수 있는 동작 수

# AI가 이 형식으로만 답하게 한다
STEP_SCHEMA = {
    'type': 'object',
    'properties': {'steps': {'type': 'array', 'items': {
        'type': 'object',
        'properties': {
            'action': {'type': 'string',
                       'enum': ['heading', 'turn', 'move', 'goto', 'stop']},
            'degrees': {'type': 'number'},
            'cm': {'type': 'number'},
            'x_cm': {'type': 'number'},
            'y_cm': {'type': 'number'},
        },
        'required': ['action'],
    }}},
    'required': ['steps'],
}
PROMPT = '''너는 바퀴 로봇의 명령 해석기다. 한국어 명령을 순서대로 동작(steps)으로 바꿔 JSON으로만 답한다.
동작 종류:
- heading: "N도 방향", "N도로". 지도 기준 절대 방향. degrees 사용
- turn: 지금 방향에서 회전. degrees 사용. 오른쪽은 +, 왼쪽은 -
- move: 직진. cm 사용. 앞은 +, 뒤는 -. 1m는 100cm
- goto: 좌표로 이동. x_cm, y_cm 사용. 출발점(원점)은 0, 0
- stop: 정지
명령에 없는 동작은 넣지 않는다. 움직임과 관계없는 말이면 steps를 빈 배열로 한다.'''
EXAMPLES = [
    ('180도 방향으로 30cm 전진해',
     [{'action': 'heading', 'degrees': 180}, {'action': 'move', 'cm': 30}]),
    ('뒤로 15센티 갔다가 왼쪽으로 90도 돌아',
     [{'action': 'move', 'cm': -15}, {'action': 'turn', 'degrees': -90}]),
    ('오른쪽으로 0.5m 가',
     [{'action': 'turn', 'degrees': 90}, {'action': 'move', 'cm': 50}]),
    ('x 20cm y -10cm로 갔다가 출발점으로 돌아와',
     [{'action': 'goto', 'x_cm': 20, 'y_cm': -10}, {'action': 'goto', 'x_cm': 0, 'y_cm': 0}]),
    ('한 변이 20cm인 정사각형을 그려',
     [{'action': 'move', 'cm': 20}, {'action': 'turn', 'degrees': 90}] * 4),
    ('오늘 날씨 어때?', []),
]


def check_steps(raw):
    """AI의 답을 검사해 안전한 동작 목록 [(종류, 값...)]으로 바꾼다"""
    def number(item, key, low, high):
        value = float(item[key])
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'값이 너무 큽니다: {value:g}')
        return round(value, 1)
    steps = []
    for item in raw:
        action = item['action']
        if action in ('heading', 'turn'):
            steps.append((action, number(item, 'degrees', -360, 360)))
        elif action == 'move':
            steps.append((action, number(item, 'cm', -200, 200)))
        elif action == 'goto':
            steps.append((action, number(item, 'x_cm', -200, 200), number(item, 'y_cm', -200, 200)))
        elif action == 'stop':
            steps.append((action,))
        else:
            raise ValueError('모르는 동작입니다')
    if len(steps) > MAX_STEPS:
        raise ValueError(f'동작은 한 번에 {MAX_STEPS}개까지 됩니다')
    return steps


def step_text(step):
    if step[0] == 'heading':
        return f'{step[1]:g}도 방향 보기'
    if step[0] == 'turn':
        return f'{"오른쪽" if step[1] >= 0 else "왼쪽"}으로 {abs(step[1]):g}도 회전'
    if step[0] == 'move':
        return f'{abs(step[1]):g}cm {"전진" if step[1] >= 0 else "후진"}'
    if step[0] == 'goto':
        return f'({step[1] / 100:g}, {step[2] / 100:g})로 이동'
    return '정지'


NUM = r'([-+]?\d+(?:\.\d+)?)'
UNIT = r'\s*(cm|센티미터|센치미터|센티|센치|m|미터)'
BACK = r'(?:뒤로|후진)'
FRONT = r'(?:앞으로|전진|직진)'
RIGHT = r'(?:오른쪽|우측)(?:으로)?'
LEFT = r'(?:왼쪽|좌측)(?:으로)?'
GO = r'(?:이동|가|갔|간)'


def to_cm(value, unit):
    return float(value) * (100 if unit in ('m', '미터') else 1)


RULES = [(re.compile(p), f) for p, f in [
    (r'(?:원점|출발점|시작점|처음\s*위치)(?:으로|로)?', lambda m: [('goto', 0.0, 0.0)]),
    (rf'x\s*[=:]?\s*{NUM}{UNIT}?\s*,?\s*y\s*[=:]?\s*{NUM}{UNIT}?(?:로|으로)?',
     lambda m: [('goto', to_cm(m[1], m[2] or m[4] or 'm'), to_cm(m[3], m[4] or m[2] or 'm'))]),
    (rf'\(\s*{NUM}\s*,\s*{NUM}\s*\)(?:로|으로)?',
     lambda m: [('goto', to_cm(m[1], 'm'), to_cm(m[2], 'm'))]),
    (rf'{RIGHT}\s*{NUM}\s*도', lambda m: [('turn', float(m[1]))]),
    (rf'{LEFT}\s*{NUM}\s*도', lambda m: [('turn', -float(m[1]))]),
    (rf'{NUM}\s*도\s*(?:{RIGHT}|우회전)', lambda m: [('turn', float(m[1]))]),
    (rf'{NUM}\s*도\s*(?:{LEFT}|좌회전)', lambda m: [('turn', -float(m[1]))]),
    (rf'우회전\s*{NUM}\s*도', lambda m: [('turn', float(m[1]))]),
    (rf'좌회전\s*{NUM}\s*도', lambda m: [('turn', -float(m[1]))]),
    (r'우회전', lambda m: [('turn', 90.0)]),
    (r'좌회전', lambda m: [('turn', -90.0)]),
    (rf'{NUM}\s*도\s*(?:방향으로|방향|로)', lambda m: [('heading', float(m[1]))]),
    (rf'{RIGHT}\s*{NUM}{UNIT}', lambda m: [('turn', 90.0), ('move', to_cm(m[1], m[2]))]),
    (rf'{LEFT}\s*{NUM}{UNIT}', lambda m: [('turn', -90.0), ('move', to_cm(m[1], m[2]))]),
    (rf'{BACK}\s*{NUM}{UNIT}(?:만큼)?', lambda m: [('move', -to_cm(m[1], m[2]))]),
    (rf'{NUM}{UNIT}(?:만큼)?\s*{BACK}', lambda m: [('move', -to_cm(m[1], m[2]))]),
    (rf'{FRONT}\s*{NUM}{UNIT}(?:만큼)?', lambda m: [('move', to_cm(m[1], m[2]))]),
    (rf'{NUM}{UNIT}(?:만큼)?\s*(?:{FRONT}|{GO})', lambda m: [('move', to_cm(m[1], m[2]))]),
    (r'멈춰|멈추|정지|스톱|stop', lambda m: [('stop',)]),
]]
FILLER = re.compile(r'(?:그리고|그다음|다음에|다음|돌아서|돌아와|돌아가|돌아|돌고|돌려|회전|이동|하고|해서|해줘|해라|해|한|가줘|가서|가고|갔다가|간|가|와|줘|뒤에|후에|뒤|후|에|고|서|다가|라|[\s,.!~])+')


def rule_parse(text):
    """자주 쓰는 명령을 규칙으로 해석한다. 조금이라도 모르는 말이 있으면 None"""
    text = text.lower().strip()
    steps, pos = [], 0
    while pos < len(text):
        for pattern, make in RULES:
            m = pattern.match(text, pos)
            if m:
                steps += make(m)
                break
        else:
            m = FILLER.match(text, pos)
            if not m:
                return None
        pos = m.end()
    return steps or None


def ollama(path, data=None, timeout=5):
    body = None if data is None else json.dumps(data).encode()
    request = urllib.request.Request(OLLAMA + path, body, {'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read())


def find_model(wanted):
    names = [m['name'] for m in ollama('/api/tags')['models']]
    if wanted:
        return wanted if wanted in names else None
    names = [n for n in names if 'embed' not in n]
    return names[0] if names else None


def ai_parse(model, text):
    messages = [{'role': 'system', 'content': PROMPT}]
    for question, steps in EXAMPLES:
        messages.append({'role': 'user', 'content': question})
        messages.append({'role': 'assistant',
                         'content': json.dumps({'steps': steps}, ensure_ascii=False)})
    messages.append({'role': 'user', 'content': text})
    answer = ollama('/api/chat', {
        'model': model, 'messages': messages, 'stream': False, 'format': STEP_SCHEMA,
        'keep_alive': '30m', 'options': {'temperature': 0, 'num_predict': 600},
    }, timeout=90)
    return check_steps(json.loads(answer['message']['content'])['steps'])


def wrap(angle):
    """각도를 -180~180도로 바꾼다"""
    return (angle + 180) % 360 - 180


class MapNode(Node):
    def __init__(self):
        super().__init__('map_node')
        self.declare_parameter('wheel_mm', 88.0)
        self.wheel_mm = float(self.get_parameter('wheel_mm').value)
        self.declare_parameter('model', '')   # 비워 두면 설치된 첫 번째 모델
        self.speed = 30
        self.lock = threading.RLock()
        self.gyro = None              # 자이로 누적 각도
        self.zero = 0.0               # Yaw 0도로 삼은 자이로 각도
        self.last_wheel = None
        self.x = 0.0
        self.y = 0.0
        self.distance = 0.0           # 지금까지 움직인 거리
        self.path = [(0.0, 0.0)]
        self.version = 0              # 지도를 지울 때마다 1씩 증가
        self.state = 'stop'           # stop, turn, settle, forward, backward, go
        self.goal = None              # 클릭한 목적지 (x, y)
        self.best = 0.0               # 목적지까지 가장 가까웠던 거리
        self.best_time = 0.0
        self.travel = 0.0             # 앞으로 +, 뒤로 -로 누적한 거리
        self.move_from = 0.0
        self.move_cm = 0.0
        self.queue = []               # AI 명령에서 남은 동작
        self.done_time = 0.0
        self.ai_id = 0                # 새 명령이나 취소가 들어오면 바뀐다
        self.ai = {'status': '대기', 'steps': [], 'now': -1, 'by': ''}
        self.rate = 0.0               # 회전 속도 (도/초)
        self.gyro_time = 0.0
        self.coast = 0.1              # 모터를 끈 뒤 미끄러지는 정도 (회전할 때마다 스스로 맞춘다)
        self.stop_rate = 0.0
        self.target = 0.0             # 목표 방향 (자이로 누적 각도 기준)
        self.turn_start = 0.0
        self.settle_time = 0.0
        self.page_time = 0.0
        self.message = '준비됨'
        self.target_pub = self.create_publisher(Float32, 'target_angle', 10)
        self.cmd_pub = self.create_publisher(Int32MultiArray, 'drive_cmd', 10)
        self.create_subscription(Float32, 'gyro_angle', self.gyro_callback, 10)
        self.create_subscription(Float32MultiArray, 'wheel_degrees', self.wheel_callback, 10)
        self.create_timer(0.05, self.loop)

    # ---------- 위치 계산 ----------
    def gyro_callback(self, msg):
        now = time.monotonic()
        with self.lock:
            if self.gyro is None:
                self.zero = msg.data
                self.target = msg.data
            else:
                dt = now - self.gyro_time
                if dt > 0:
                    self.rate += ((msg.data - self.gyro) / dt - self.rate) * 0.3
            self.gyro_time = now
            self.gyro = msg.data

    def wheel_callback(self, msg):
        left, right = msg.data
        with self.lock:
            last = self.last_wheel
            self.last_wheel = (left, right)
            if last is None or self.gyro is None:
                return
            d_left, d_right = left - last[0], right - last[1]
            if abs(d_left) > 720 or abs(d_right) > 720:    # 말이 안 되는 값은 무시
                return
            # 두 바퀴의 평균 회전 각도 -> 거리(m)
            degrees = (d_left + d_right) / 2
            moved = degrees / 360 * math.pi * self.wheel_mm / 1000
            yaw = math.radians(self.gyro - self.zero)
            self.x += moved * math.sin(yaw)
            self.y += moved * math.cos(yaw)
            self.distance += abs(moved)
            self.travel += moved
            if math.dist((self.x, self.y), self.path[-1]) > 0.005:
                self.path.append((round(self.x, 4), round(self.y, 4)))

    # ---------- 움직임 ----------
    def set_target(self, angle):
        self.target = angle
        msg = Float32()
        msg.data = float(angle)
        self.target_pub.publish(msg)

    def clear_ai(self, status):
        """남은 AI 동작을 버린다"""
        self.ai_id += 1
        if self.queue or self.ai['status'] in ('해석 중', '실행 중'):
            self.ai = {**self.ai, 'status': status, 'now': -1}
        self.queue = []

    def fail(self, message):
        self.goal = None
        self.state, self.message = 'stop', message
        self.clear_ai('실패: ' + message)

    def done(self, message):
        self.goal = None
        self.state, self.message = 'stop', message
        self.done_time = time.monotonic()

    def run_text(self, text):
        """글 명령을 받아 따로 도는 스레드에서 해석한다"""
        text = text.strip()
        if not text or len(text) > 200:
            raise ValueError('명령을 1~200자로 입력하세요')
        if re.search(r'지\s*(?:마|말)', text):     # 반대로 움직이는 사고를 막는다
            raise ValueError('"하지 마"가 들어간 명령은 쓸 수 없습니다. 할 동작만 적어주세요')
        with self.lock:
            self.goal = None
            self.state, self.message = 'stop', '명령을 해석하는 중'
            self.clear_ai('취소됨')
            my_id = self.ai_id
            rule = rule_parse(text)
            if rule == [('stop',)]:               # 정지는 AI를 기다리지 않는다
                self.message = '정지'
                self.ai = {'status': '정지', 'steps': [], 'now': -1, 'by': ''}
                return
            if self.gyro is None or self.last_wheel is None:
                self.message = '준비됨'
                raise ValueError('센서나 모터가 아직 연결되지 않았습니다')
            self.ai = {'status': '해석 중', 'steps': [], 'now': -1, 'by': ''}
        threading.Thread(target=self.understand, args=(text, rule, my_id), daemon=True).start()

    def understand(self, text, rule, my_id):
        steps, by, problem = None, '', ''
        try:
            model = find_model(self.get_parameter('model').value)
            if model is None:
                problem = 'AI 모델이 없습니다'
            else:
                steps, by = ai_parse(model, text), f'AI ({model})'
        except (OSError, ValueError, KeyError, TypeError) as e:
            bad = isinstance(e, ValueError) and not isinstance(e, json.JSONDecodeError)
            problem = str(e) if bad else 'AI를 쓸 수 없습니다'
            self.get_logger().warn(f'{problem}: {e}')
        try:
            if rule is not None:                  # 분명한 명령은 규칙으로 한 번 더 확인
                rule = check_steps([dict(zip(
                    ('action', *{'heading': ('degrees',), 'turn': ('degrees',), 'move': ('cm',),
                                 'goto': ('x_cm', 'y_cm'), 'stop': ()}[s[0]]), s)) for s in rule])
                if steps != rule:
                    by = '규칙 (AI 결과와 달라서)' if steps is not None else f'규칙 ({problem})'
                    steps = rule
        except ValueError as e:
            steps, problem = None, str(e)
        with self.lock:
            if my_id != self.ai_id:               # 그 사이에 취소됐다
                return
            if not steps:
                reason = problem if steps is None else '움직이는 명령으로 이해하지 못했습니다'
                self.message = reason
                self.ai = {'status': '실패: ' + reason, 'steps': [], 'now': -1, 'by': by}
                return
            self.ai = {'status': '실행 중', 'steps': [step_text(s) for s in steps], 'now': -1, 'by': by}
            self.queue = list(steps)
            self.done_time = 0.0

    def next_step(self):
        """AI 동작을 하나 꺼내 시작한다"""
        step = self.queue.pop(0)
        self.ai = {**self.ai, 'now': self.ai['now'] + 1}
        self.message = step_text(step)
        yaw = self.gyro - self.zero
        if step[0] == 'heading':
            self.start_turn(self.gyro + wrap(step[1] - yaw))
        elif step[0] == 'turn':
            # 앞 동작의 목표에서 이어 돌아야 오차가 쌓이지 않는다
            base = self.target if abs(self.target - self.gyro) < 10 else self.gyro
            self.start_turn(base + step[1])
        elif step[0] == 'move':
            far = abs(self.target - self.gyro) > 15
            self.set_target(self.gyro if far else self.target)
            self.move_from, self.move_cm = self.travel, step[1]
            self.state = 'move'
            self.best, self.best_time = 0.0, time.monotonic()
        elif step[0] == 'goto':
            self.start_goto(step[1] / 100, step[2] / 100)
        else:
            self.done('정지')

    def start_turn(self, target):
        self.set_target(target)
        self.state = 'turn'
        self.turn_start = time.monotonic()

    def update_move(self, now):
        """정해진 거리만큼 직진한다. 이번에 쓸 속도를 돌려준다"""
        sign = 1 if self.move_cm >= 0 else -1
        gone = (self.travel - self.move_from) * sign
        left = abs(self.move_cm) / 100 - gone
        if left < 0.01:
            self.done(f'{abs(self.move_cm):g}cm 이동 완료')
            return 0
        if gone > self.best + 0.005:
            self.best, self.best_time = gone, now
        if now - self.best_time > 3:
            self.fail('바퀴가 움직이지 않아 정지')
            return 0
        slow = left < 0.1 and now - self.best_time < 0.7
        return sign * (min(self.speed, 20) if slow else self.speed)

    def goal_offset(self):
        """목적지까지의 거리(m)와 지금 방향에서 돌아야 할 각도"""
        dx, dy = self.goal[0] - self.x, self.goal[1] - self.y
        bearing = math.degrees(math.atan2(dx, dy))
        return math.hypot(dx, dy), wrap(bearing - (self.gyro - self.zero))

    def go_to(self, x, y):
        with self.lock:
            if self.gyro is None or self.last_wheel is None:
                raise ValueError('센서나 모터가 아직 연결되지 않았습니다')
            if not (math.isfinite(x) and math.isfinite(y)) or max(abs(x), abs(y)) > 5:
                raise ValueError('좌표는 -5~5m로 입력하세요')
            self.clear_ai('취소됨')
            self.start_goto(x, y)

    def start_goto(self, x, y):
        self.goal = (x, y)
        distance, turn = self.goal_offset()
        if distance < 0.05:
            self.done('이미 그 위치에 있습니다')
            return
        self.message = f'({x:.2f}, {y:.2f})로 이동 중'
        if abs(turn) < 8:
            self.start_go()
        else:
            self.start_turn(self.gyro + turn)

    def start_go(self):
        distance, turn = self.goal_offset()
        self.set_target(self.gyro + turn)
        self.state = 'go'
        self.best, self.best_time = distance, time.monotonic()

    def update_go(self, now):
        """목적지로 직진하며 방향을 고친다. 이번에 쓸 속도를 돌려준다"""
        distance, turn = self.goal_offset()
        # 가까워졌거나 목적지를 지나쳤으면 도착
        if distance < 0.03 or abs(turn) > 90:
            self.done(f'도착 (오차 {distance * 100:.0f}cm)')
            return 0
        if distance < self.best - 0.01:
            self.best, self.best_time = distance, now
        if now - self.best_time > 3:
            self.fail('가까워지지 않아 정지')
            return 0
        # 목적지 바로 앞에서는 각도가 크게 튀므로 방향을 고치지 않는다
        if distance > 0.15 and abs(self.gyro + turn - self.target) > 3:
            self.set_target(self.gyro + turn)
        if distance < 0.15 and now - self.best_time < 0.7:
            return min(self.speed, 20)            # 도착 직전에는 천천히
        return self.speed

    def command(self, name, value=None):
        with self.lock:
            if name not in ('wheel', 'speed'):
                self.goal = None                  # 다른 버튼을 누르면 목적지와 AI 명령 취소
                self.clear_ai('취소됨')
            if name == 'stop':
                self.state, self.message = 'stop', '정지'
            elif name == 'wheel':
                if not 10 <= value <= 300:
                    raise ValueError('바퀴지름은 10~300mm로 입력하세요')
                self.wheel_mm = value
                self.message = f'바퀴지름 {value:g}mm'
            elif name == 'speed':
                if not 10 <= value <= 60:
                    raise ValueError('속도는 10~60으로 입력하세요')
                self.speed = int(value)
                self.message = f'속도 {self.speed}'
            elif self.gyro is None or self.last_wheel is None:
                raise ValueError('센서나 모터가 아직 연결되지 않았습니다')
            elif name == 'reset':
                self.state = 'stop'
                self.x = self.y = self.distance = 0.0
                self.path = [(0.0, 0.0)]
                self.zero = self.gyro
                self.set_target(self.gyro)
                self.version += 1
                self.message = '지도 초기화, 지금 방향이 0도'
            elif name == 'yaw':
                if not -360 <= value <= 360:
                    raise ValueError('각도는 -360~360으로 입력하세요')
                # 가까운 쪽으로 돈다
                yaw = self.gyro - self.zero
                self.set_target(self.gyro + wrap(value - yaw))
                self.state = 'turn'
                self.turn_start = time.monotonic()
                self.message = f'{value:g}도로 회전 중'
            elif name in ('forward', 'backward'):
                # 손으로 차를 돌려놓았다면 지금 방향으로 간다
                far = abs(self.target - self.gyro) > 15
                self.set_target(self.gyro if far else self.target)
                self.state = name
                self.message = '전진' if name == 'forward' else '후진'
            else:
                raise ValueError('모르는 명령입니다')

    def loop(self):
        with self.lock:
            now = time.monotonic()
            if self.state != 'stop' and now - self.page_time > PAGE_TIMEOUT:
                self.fail('웹 화면이 끊겨 정지')
                self.get_logger().warn(self.message)
            if self.state == 'stop' and self.ai['status'] == '실행 중' and now - self.done_time > 0.5:
                if now - self.page_time > PAGE_TIMEOUT:
                    self.fail('웹 화면이 끊겨 정지')
                elif self.queue:
                    self.next_step()
                else:
                    self.ai = {**self.ai, 'status': '완료', 'now': -1}
            if self.state in ('turn', 'settle'):
                self.update_turn(now)
            base = {'forward': self.speed, 'backward': -self.speed}.get(self.state, 0)
            if self.state == 'go':
                base = self.update_go(now)
            elif self.state == 'move':
                base = self.update_move(now)
            on = self.state in ('turn', 'forward', 'backward', 'go', 'move')
        msg = Int32MultiArray()
        msg.data = [int(on), int(base)]
        self.cmd_pub.publish(msg)

    def update_turn(self, now):
        left = self.target - self.gyro            # 남은 각도
        error = abs(left)
        if now - self.turn_start > 8:
            self.fail(f'회전을 끝내지 못했습니다 (오차 {error:.1f}도)')
        elif self.state == 'turn':
            # 끈 뒤에도 조금 더 돌기 때문에 그만큼 미리 멈춘다
            toward = self.rate * left > 0
            if error < 1.5 or (toward and error < abs(self.rate) * self.coast):
                self.state, self.settle_time = 'settle', now
                self.stop_rate = self.rate
        elif now - self.settle_time > 0.4:
            if abs(self.stop_rate) > 20:          # 지나쳤으면 다음엔 더 일찍 멈춘다
                passed = -left / self.stop_rate
                self.coast = max(0.0, min(0.5, self.coast + 0.6 * passed))
            if self.goal is not None and error < 10:
                self.start_go()                   # 작은 차이는 달리면서 고친다
            elif error > 3:
                self.set_target(self.target)
                self.state = 'turn'
            else:
                self.done(f'회전 완료 (오차 {error:.1f}도)')

    # ---------- 웹 화면 ----------
    def snapshot(self, version, start):
        with self.lock:
            self.page_time = time.monotonic()
            if version != self.version or start > len(self.path):
                start = 0
            yaw = 0.0 if self.gyro is None else self.gyro - self.zero
            return {
                'ready': self.gyro is not None and self.last_wheel is not None,
                'gyro': self.gyro is not None, 'wheel': self.last_wheel is not None,
                'version': self.version, 'start': start, 'path': self.path[start:],
                'x': self.x, 'y': self.y, 'yaw': wrap(yaw), 'distance': self.distance,
                'state': self.state, 'message': self.message,
                'goal': self.goal, 'ai': self.ai, 'wheel_mm': self.wheel_mm, 'speed': self.speed,
            }

    def save(self):
        if len(self.path) < 2:
            return
        with open(os.path.join(SAVE_DIR, 'robot_map.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['x_m', 'y_m'])
            writer.writerows(self.path)
        print('경로 저장: ~/Desktop/robot_map.csv', flush=True)


class Handler(BaseHTTPRequestHandler):
    node = None

    def reply(self, code, body, kind):
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith('/state'):
            try:
                version, start = map(int, self.path.split('?')[1].split(','))
            except (IndexError, ValueError):
                version, start = -1, 0
            body = json.dumps(self.node.snapshot(version, start)).encode()
            self.reply(200, body, 'application/json')
        else:
            self.reply(200, PAGE.encode(), 'text/html; charset=utf-8')

    def do_POST(self):
        # 다른 웹페이지가 몰래 조종하지 못하게 이 화면에서 보낸 것만 받는다
        if self.headers.get('Content-Type') != 'application/json':
            self.reply(400, b'{}', 'application/json')
            return
        try:
            data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if data.get('name') == 'goto':
                self.node.go_to(float(data['x']), float(data['y']))
                self.reply(200, b'{}', 'application/json')
                return
            if data.get('name') == 'text':
                self.node.run_text(str(data['text']))
                self.reply(200, b'{}', 'application/json')
                return
            value = data.get('value')
            value = None if value is None else float(value)
            if value is not None and not math.isfinite(value):
                raise ValueError('숫자를 입력하세요')
            self.node.command(data['name'], value)
            self.reply(200, b'{}', 'application/json')
        except (ValueError, TypeError, KeyError) as e:
            body = json.dumps({'error': str(e)}).encode()
            self.reply(400, body, 'application/json')

    def log_message(self, *args):
        pass


def start_web(node):
    Handler.node = node
    try:
        server = ThreadingHTTPServer(('0.0.0.0', WEB_PORT), Handler)
    except OSError as e:
        raise SystemExit(f'화면을 열 수 없습니다. 이미 실행 중인지 확인하세요: {e}')
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(('192.168.137.1', 9))    # 실제 전송 없이 내 주소만 확인
            ip = sock.getsockname()[0]
    except OSError:
        ip = 'localhost'
    print(f'지도 주소: http://{ip}:{WEB_PORT}', flush=True)


def warm_up(wanted):
    try:
        model = find_model(wanted)
        if model is None:
            print('AI 모델을 찾지 못했습니다. 기본 명령만 규칙으로 해석합니다', flush=True)
            return
        print(f'AI 모델 준비 중: {model}', flush=True)
        ollama('/api/generate', {'model': model, 'keep_alive': '30m'}, timeout=180)
        print(f'AI 모델 준비됨: {model}', flush=True)
    except (OSError, ValueError, KeyError) as e:
        print(f'Ollama에 연결하지 못했습니다. 기본 명령만 규칙으로 해석합니다 ({e})', flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = MapNode()
    start_web(node)
    threading.Thread(target=warm_up, args=(node.get_parameter('model').value,), daemon=True).start()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.save()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


PAGE = r'''<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>로봇 맵핑</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0c1530;color:#e9efff;font:15px/1.4 system-ui,"Malgun Gothic",sans-serif;height:100vh;display:flex;flex-direction:column}
header{display:flex;flex-wrap:wrap;gap:4px 16px;align-items:baseline;padding:12px 18px}h1{font-size:20px;margin:0}#msg{color:#a9bce8}
main{flex:1;display:flex;gap:12px;padding:0 18px 18px;min-height:0}#wrap{flex:1;position:relative;min-width:0;min-height:320px}canvas{position:absolute;inset:0;width:100%;height:100%;background:#101c42;border-radius:8px}
aside{width:250px;overflow:auto;display:flex;flex-direction:column;gap:8px}h2{font-size:13px;margin:8px 0 0;color:#a9bce8}
button,input{font:inherit;width:100%;padding:9px;border-radius:6px;border:1px solid transparent}button{color:#fff;font-weight:600;cursor:pointer}button:focus-visible,input:focus-visible{outline:2px solid #ffd166}
input{background:#fff;color:#111;text-align:center}.row{display:flex;gap:8px}.row button{width:92px;flex:none}
.b{background:#2f62d9}.f{background:#1f7f4c}#ai{font-size:13px;color:#cdd9f7;white-space:pre-line}.a{background:#7442c8}.s{background:#c4303f;padding:14px}.g{background:#3a4a7d}
label{font-size:13px;color:#a9bce8}.card{background:#17265a;border-radius:6px;padding:8px 12px;display:flex;justify-content:space-between}.card b{font-variant-numeric:tabular-nums}
@media(max-width:700px){body{height:auto}main{flex-direction:column}aside{width:auto}#wrap{flex:none;height:55vh}}
</style></head><body>
<header><h1>로봇 맵핑</h1><span id="msg" role="status">연결 중</span></header>
<main><div id="wrap"><canvas id="c"></canvas></div><aside>
<h2>YAW CONTROL (도)</h2><form class="row" id="fy"><input id="yaw" inputmode="decimal" value="90" aria-label="목표 각도"><button class="b">SET YAW</button></form>
<h2>MOTION CONTROL</h2><button class="f" data-c="forward">▲ FORWARD</button><button class="b" data-c="backward">▼ BACKWARD</button><button class="s" data-c="stop">■ STOP</button><button class="g" data-c="reset">RESET MAP</button>
<h2>AI COMMAND</h2><form id="fa"><input id="txt" maxlength="200" style="text-align:left" placeholder="180도 방향으로 30cm 전진해" aria-label="글로 명령하기"><button class="a" style="margin-top:8px">실행</button></form><button class="s" style="padding:9px" data-c="stop">AI 취소</button><div id="ai" role="status"></div>
<h2>좌표로 이동 (지도를 클릭해도 됩니다)</h2><form class="row" id="fg"><input id="gx" inputmode="decimal" placeholder="X" aria-label="X 좌표 (m)"><input id="gy" inputmode="decimal" placeholder="Y" aria-label="Y 좌표 (m)"><button class="b">이동</button></form>
<h2>ROBOT POSITION</h2><div class="card"><span>X</span><b id="x">-</b></div><div class="card"><span>Y</span><b id="y">-</b></div><div class="card"><span>YAW</span><b id="w">-</b></div><div class="card"><span>이동 거리</span><b id="d">-</b></div>
<h2>설정</h2><label for="wheel">바퀴지름 (mm)</label><form class="row" id="fw"><input id="wheel" inputmode="decimal"><button class="g">적용</button></form>
<label for="speed">속도 (10~60)</label><form class="row" id="fs"><input id="speed" inputmode="numeric"><button class="g">적용</button></form>
</aside></main>
<script>
const $=i=>document.getElementById(i),c=$('c'),g=c.getContext('2d');let path=[],ver=-1,s=null,view=1,lost=0,err='',errT=0;
let K1=1;async function send(name,value,extra){try{const r=await fetch('/cmd',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,value,...extra})});if(!r.ok)throw Error((await r.json()).error);err=''}catch(e){err=e.message||'전송 실패';errT=Date.now()}show()}
document.querySelectorAll('[data-c]').forEach(b=>b.onclick=()=>send(b.dataset.c));
for(const[f,i,n]of[['fy','yaw','yaw'],['fw','wheel','wheel'],['fs','speed','speed']])$(f).onsubmit=e=>{e.preventDefault();const v=$(i).value.trim();v===''||isNaN(v)?(err='숫자를 입력하세요',errT=Date.now(),show()):send(n,+v)};
function show(){$('msg').textContent=lost>3?'연결 끊김':err&&Date.now()-errT<4000?err:!s?'연결 중':!s.gyro?'자이로센서 기다리는 중':!s.wheel?'모터 기다리는 중':s.message}
function showAi(a){$('ai').textContent=`AI: ${a.status}`+(a.by?`\n해석: ${a.by}`:'')+a.steps.map((t,i)=>`\n${i===a.now?'▶':'·'} ${t}`).join('')}
function draw(){
 const W=c.clientWidth,H=c.clientHeight,r=devicePixelRatio||1;if(c.width!=W*r||c.height!=H*r){c.width=W*r;c.height=H*r}g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,W,H);
 let m=.9;for(const p of s&&s.goal?path.concat([s.goal]):path)m=Math.max(m,Math.abs(p[0])*2.4*Math.min(W,H)/W,Math.abs(p[1])*2.4*Math.min(W,H)/H);view+=(m-view)*.2;
 const k=K1=Math.min(W,H)/view,X=v=>W/2+v*k,Y=v=>H/2-v*k,st=[.1,.2,.5,1,2,5,10].find(a=>a*k>=26)||20;
 g.lineWidth=1;g.strokeStyle='#22357a';g.beginPath();for(let i=-Math.ceil(W/2/k/st);i*st*k<=W/2;i++){g.moveTo(X(i*st),0);g.lineTo(X(i*st),H)}for(let i=-Math.ceil(H/2/k/st);i*st*k<=H/2;i++){g.moveTo(0,Y(i*st));g.lineTo(W,Y(i*st))}g.stroke();
 g.fillStyle='#e9efff';g.font='14px system-ui';g.textAlign='right';g.fillText('N ↑',W-14,24);g.fillText('한 칸 '+st+' m',W-14,H-14);
 if(!s)return;g.textAlign='left';g.fillText(`X: ${s.x.toFixed(2)} m   Y: ${s.y.toFixed(2)} m`,14,24);
 g.strokeStyle='#8fd3ff';g.lineWidth=3;g.lineJoin='round';g.beginPath();path.forEach((p,i)=>i?g.lineTo(X(p[0]),Y(p[1])):g.moveTo(X(p[0]),Y(p[1])));g.lineTo(X(s.x),Y(s.y));g.stroke();
 if(s.goal){const a=X(s.goal[0]),b=Y(s.goal[1]);g.strokeStyle='#ff9f6b';g.lineWidth=2;g.setLineDash([6,5]);g.beginPath();g.moveTo(X(s.x),Y(s.y));g.lineTo(a,b);g.stroke();g.setLineDash([]);g.beginPath();g.arc(a,b,10,0,7);g.moveTo(a-15,b);g.lineTo(a+15,b);g.moveTo(a,b-15);g.lineTo(a,b+15);g.stroke();g.fillStyle='#ffd9c4';g.fillText(`(${s.goal[0].toFixed(2)}, ${s.goal[1].toFixed(2)})`,a+16,b-10)}
 g.fillStyle='#fff';g.beginPath();g.arc(X(0),Y(0),5,0,7);g.fill();g.fillText('START',X(0)+9,Y(0)+20);
 g.save();g.translate(X(s.x),Y(s.y));g.rotate(s.yaw*Math.PI/180);g.fillStyle='#3f7cf0';g.strokeStyle='#fff';g.lineWidth=2;g.fillRect(-14,-14,28,28);g.strokeRect(-14,-14,28,28);g.strokeStyle=g.fillStyle='#ffd166';g.lineWidth=3;g.beginPath();g.moveTo(0,0);g.lineTo(0,-30);g.stroke();g.beginPath();g.moveTo(-6,-28);g.lineTo(6,-28);g.lineTo(0,-39);g.fill();g.restore()}
$('fa').onsubmit=e=>{e.preventDefault();const t=$('txt').value.trim();t?send('text',undefined,{text:t}):(err='명령을 입력하세요',errT=Date.now(),show())};
// 지도 클릭: 그 좌표로 이동
c.style.cursor='crosshair';const goTo=(x,y)=>send('goto',undefined,{x,y});
c.onclick=e=>{const b=c.getBoundingClientRect();goTo(+((e.clientX-b.left-b.width/2)/K1).toFixed(3),+((b.height/2-e.clientY+b.top)/K1).toFixed(3))};
$('fg').onsubmit=e=>{e.preventDefault();const x=$('gx').value.trim(),y=$('gy').value.trim();x===''||y===''||isNaN(x)||isNaN(y)?(err='X와 Y에 숫자를 입력하세요',errT=Date.now(),show()):goTo(+x,+y)};
// 키보드 조종: W/S는 누르는 동안만 이동, A/D는 30도씩 회전, 스페이스는 정지
let held='';const K={KeyW:'forward',ArrowUp:'forward',KeyS:'backward',ArrowDown:'backward',KeyA:-30,ArrowLeft:-30,KeyD:30,ArrowRight:30,Space:'stop'};
const typing=e=>e.target.tagName==='INPUT'||e.ctrlKey||e.altKey||e.metaKey;
addEventListener('keydown',e=>{const k=K[e.code];if(!k||typing(e))return;e.preventDefault();if(e.repeat||!s)return;
 if(typeof k==='number'){held='';send('yaw',s.yaw+k)}else{held=k==='stop'?'':e.code;send(k)}});
const release=()=>{if(held){held='';send('stop')}};
addEventListener('keyup',e=>{if(e.code==='Space'&&!typing(e))e.preventDefault();if(e.code===held)release()});addEventListener('blur',release);
let first=true;async function poll(){
 try{const d=await(await fetch(`/state?${ver},${path.length}`)).json();path=path.slice(0,d.start).concat(d.path);ver=d.version;s=d;lost=0;
  $('x').textContent=d.x.toFixed(3)+' m';$('y').textContent=d.y.toFixed(3)+' m';$('w').textContent=d.yaw.toFixed(1)+'°';$('d').textContent=d.distance.toFixed(3)+' m';if(first){$('wheel').value=d.wheel_mm;$('speed').value=d.speed;first=false}
 showAi(d.ai)}catch(e){lost++}show();draw();setTimeout(poll,100)}
addEventListener('resize',draw);poll();
</script></body></html>
'''

if __name__ == '__main__':
    main()
