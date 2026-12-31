# 자율주행 2: 지도 + AI 어시스턴트 대화 + 출발/긴급 정지
# 같은 폴더의 final_drive.py(차선 주행, 마커, STOP)를 그대로 불러와 쓴다. final_drive.py는 따로 실행하지 않는다
# VS Code에서 실행(▶)하고 브라우저로 http://localhost:8000 을 연다. 끝내기: 터미널에서 Ctrl+C
import glob
import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import cv2
import numpy as np

import final_drive as D

D.setting['kp'] = 1.35    # 꺾는 세기. 코너에서 바깥으로 밀리면 0.1 키우고, 안쪽 선을 밟거나 흔들리면 0.1 줄임
LAST_CORNER = 2.0          # 갈림길(정지로 가는 마지막 코너)을 이만큼(cm) 더 크게 돎. 좌우 여유가 2cm 남짓이라 3을 넘기면 바깥 선을 밟음
CORNER4 = 5.0              # 4번째 코너에서 가운데보다 이만큼(cm) 바깥(왼쪽)으로 돎. 좁게 돌면 1 키우고, 크게 돌면 1 줄임

# ---------------- 목적지 ----------------
# 갈림길에서 어느 쪽인지 (로봇이 보는 방향 기준). 반대면 'left'와 'right'를 서로 바꾼다
PLACES = {'학교': 'left', '집': 'right'}
WORDS = {'학교': r'학교|등교', '집': r'(?<![모고편수])집(?![중합착게어])|귀가|하교|퇴근'}      # 이렇게 말해도 알아들음
START_AT = 15          # 출발할 때 바퀴 축이 트랙 시작 끝에서 들어온 거리(cm), 대략
OLLAMA = 'http://127.0.0.1:11434'
MODELS = ['exaone3.5:2.4b', 'qwen2.5:3b', 'qwen2.5:1.5b', 'qwen2.5:0.5b', 'qwen2.5']     # 설치된 것 중 앞에 있는 것부터 씀
LLM_WAIT = 40          # AI 답을 기다리는 최대 시간(초). 넘으면 규칙으로 알아들음

# ---------------- 지도 (트랙 사진에서 잰 도로 가운데 선, cm) ----------------
ROAD = [(-118, 104), (-118, 36), (-208, 36), (-208, 81.5), (-164, 81.5)]
FORK = (-164, 172.5)
ENDS = {'left': (-97, 172.5), 'right': (-230, 172.5)}
SIGN_LEFT = 12         # 도로 끝에서 STOP 표지판까지


def to(place):
    return place + ('으로' if (ord(place[-1]) - 0xAC00) % 28 not in (0, 8) else '로')


def rounded(points, radius=22):
    """꺾인 곳을 둥글게 만든 길을 1cm 간격 점으로 바꾼다"""
    p = [np.array(q, float) for q in points]
    line = [p[0]]
    for a, b, c in zip(p, p[1:], p[2:]):
        r = min(radius, np.linalg.norm(b - a) / 2, np.linalg.norm(c - b) / 2)
        u, v = b + (a - b) / np.linalg.norm(a - b) * r, b + (c - b) / np.linalg.norm(c - b) * r
        middle = u + v - b
        for t in np.linspace(0, math.pi / 2, 12):
            line.append(middle + (u - middle) * math.cos(t) + (v - middle) * math.sin(t))
    line.append(p[-1])
    line = np.array(line)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    grid = np.arange(0, s[-1], 1.0)
    return np.stack([np.interp(grid, s, line[:, 0]), np.interp(grid, s, line[:, 1])], axis=1)


ROUTES = {side: rounded(ROAD + [FORK, ENDS[side]]) for side in ENDS}
HEADINGS = {}
for _side, _line in ROUTES.items():
    _step = np.gradient(_line, axis=0)
    HEADINGS[_side] = np.unwrap(np.arctan2(_step[:, 1], _step[:, 0]))       # 오른쪽으로 돌면 +
_apart = np.linalg.norm(ROUTES['left'][:300] - ROUTES['right'][:300], axis=1)
FORK_AT = float(np.argmax(_apart > 0.5)) + 22   # 갈림길 가운데까지


# 갈림길 앞의 마지막 코너(오른쪽)에서 60도 돌았을 때의 자리. 여기를 지나야 갈림길이 나온다
_turn = HEADINGS['left'][:int(FORK_AT) - 25] - HEADINGS['left'][0]
CORNER_AT = int(_turn.argmin() + np.argmax(_turn[_turn.argmin():] > _turn.min() + math.radians(60)))


class Tracker:
    """바퀴가 굴러간 거리와 돈 각도를 지도의 굽은 모양과 맞춰, 지금 길의 어디쯤인지 구한다.
    바퀴가 헛돌아 거리가 길게 재져도, 마지막 코너를 돈 것을 확인한 자리에서 위치를 다시 맞춘다"""

    def __init__(self):
        self.base = None                     # 출발점에 있을 때의 바퀴 기록
        self.rows = []                       # (간 거리, 돈 각도)
        self.offset, self.stretch = float(START_AT), 1.0
        self.place = float(START_AT)
        self.last_fit = 0.0
        self.low = 0.0                       # 지금까지 왼쪽으로 가장 많이 돈 각도
        self.turn = 0.0
        self.corner = False                  # 마지막 코너를 돌았는지
        self.far = 0.0                       # 굴러간 거리
        self.turned = False                  # 갈림길에서 정지 쪽으로 다 돌았는지
        self.pushed, self.shift_at = 0.0, 0.0      # 지금 바깥으로 미는 양(cm), 그때의 굴러간 거리

    def home(self):
        self.__init__()

    def shift(self):
        """3번째 코너를 거의 돈 때부터 4번째 코너를 다 돌 때까지만 바깥쪽으로 붙는다"""
        return CORNER4 if self.low < math.radians(-215) and self.turn < self.low + math.radians(75) else 0

    def last_corner(self):
        """갈림길 앞에서 시작해, 정지 쪽으로 60도 돌 때까지. 각도가 틀리게 재지면 갈림길을 25cm 지난 곳에서 끝낸다"""
        if not self.corner or self.place < FORK_AT - 35:
            return False
        if abs(self.turn - self.low - math.pi / 2) > math.radians(60) or self.place > FORK_AT + 25:
            self.turned = True
        return not self.turned

    def smooth(self, goal):
        """바깥으로 미는 양을 바꿀 때: 밀기 시작은 빠르게, 풀 때는 25cm쯤에 걸쳐 천천히 (한 번에 풀면 로봇이 확 꺾임)"""
        step = max(0.0, self.far - self.shift_at)
        self.shift_at = self.far
        step *= 1.0 if abs(goal) > abs(self.pushed) and goal * self.pushed >= 0 else 0.2
        self.pushed += max(-step, min(step, goal - self.pushed))
        return self.pushed

    def before_corner(self):
        """왼쪽으로 크게 돌았는데 아직 마지막 코너를 안 돌았으면, 갈림길일 수 없는 자리"""
        return not self.corner and self.low < math.radians(-60)

    def update(self, travel, side, now):
        if self.base is None:
            self.base = travel
        left, right = travel[0] - self.base[0], travel[1] - self.base[1]
        far, turn = (left + right) / 2, (left - right) / D.WHEEL_GAP
        self.low, self.turn, self.far = min(self.low, turn), turn, far
        if not self.rows or far - self.rows[-1][0] > 3:
            self.rows.append((far, turn))
        if not self.corner:
            if now - self.last_fit > 0.5 and len(self.rows) > 5:
                self.last_fit = now
                self.fit(side or 'left')
            if self.low < math.radians(-150) and turn > self.low + math.radians(60):
                self.corner = True
                self.stretch = min(1.2, max(0.6, (CORNER_AT - START_AT) / max(far, 1)))
                self.offset = CORNER_AT - far * self.stretch
        last = len(ROUTES['left']) - 1 - SIGN_LEFT if self.corner else CORNER_AT
        self.place = max(0.0, min(far * self.stretch + self.offset, last))

    def fit(self, side):
        far, turn = np.array(self.rows[-160:]).T
        shape = HEADINGS[side]
        grid = np.arange(len(shape))
        best = (1e9, self.offset, self.stretch)
        offsets = np.arange(3, 45, 2.0)
        for stretch in (0.65, 0.75, 0.85, 0.92, 1.0, 1.08):      # 바퀴가 헛돈 만큼 실제 거리는 짧음
            want = np.interp(far[None] * stretch + offsets[:, None], grid, shape) - shape[0]
            for scale in (0.9, 1.0, 1.1):                         # 바퀴 간격이 조금 틀려도 맞도록
                cost = ((want - turn[None] * scale) ** 2).mean(axis=1) + 0.3 * (scale - 1) ** 2 + 0.3 * (stretch - 1) ** 2
                cost += 0.02 * ((offsets - START_AT) / 15) ** 2
                if cost.min() < best[0]:
                    best = (cost.min(), offsets[cost.argmin()], stretch)
        self.offset += (best[1] - self.offset) * 0.5
        self.stretch += (best[2] - self.stretch) * 0.5


class App:
    """화면, 대화, 주행을 잇는다"""

    def __init__(self):
        self.lock = threading.RLock()
        self.tracker = Tracker()
        self.wheels = None
        self.place = None                    # 고른 목적지
        self.status = 'READY'                # READY, DRIVING, STOPPED, ARRIVED
        self.started = False
        self.messages = []
        self.talk = []                       # AI와 나눈 대화 (들은 말, 답)
        self.model = None
        self.cpu_only = False
        self.loading = False                 # AI 모델을 메모리에 올리는 중
        self.thinking = False
        self.ask_start = 0.0
        self.later = None                    # 달리는 중에 들은, 도착하면 답할 말
        self.jobs = threading.Semaphore(1)
        self.say('assistant', '안녕하세요! 자율주행 어시스턴트입니다. "학교로 가줘", "집에 가자", "멈춰", '
                              '"현재 상태 알려줘"처럼 입력하거나 버튼을 눌러 주세요.')

    def say(self, who, text, how=''):
        with self.lock:
            self.messages.append({'id': len(self.messages), 'who': who, 'text': text, 'how': how,
                                  'time': time.strftime('%H:%M:%S')})
        print(f'[{who}] {text}', flush=True)

    # ---------- 주행 명령 ----------
    def side(self):
        return PLACES.get(self.place) or D.state['direction']

    def start(self):
        with self.lock:
            if D.state['run']:
                return '이미 주행 중입니다.'
            if self.status == 'ARRIVED':
                return '이미 도착했습니다. 로봇을 출발점에 놓고 "출발점에 놓음" 버튼을 누른 뒤 출발해 주세요.'
            D.state['page_time'] = time.monotonic()
            D.state['text'] = '출발 준비'
            self.status, self.started = 'DRIVING', True
            D.state['run'] = True
            if self.place:
                return f'네, {to(self.place)} 출발합니다! 갈림길에서 {D.KOREAN[PLACES[self.place]]}으로 갑니다.'
            return '출발합니다. 목적지가 없어서 바닥의 마커를 보고 방향을 정합니다.'

    def stop(self):
        with self.lock:
            running = D.state['run']
            D.state['run'], self.started, self.ask_start = False, False, 0.0
            D.state['text'] = '정지'
            if running:
                self.status = 'STOPPED'
                return '긴급 정지했습니다. 이어서 가려면 "출발해"라고 해주세요.'
            return '지금 멈춰 있습니다.'

    def go_to(self, place):
        with self.lock:
            if D.state['run'] and self.tracker.place > FORK_AT - 60:
                return '갈림길에 거의 다 와서 지금은 목적지를 바꿀 수 없습니다.'
            self.place = place
            text = f'목적지를 {to(place)} 정했습니다. 갈림길에서 {D.KOREAN[PLACES[place]]}으로 갑니다.'
            return text if D.state['run'] else text + ' 준비되면 "출발해"라고 해주세요.'

    def speed(self, change):
        old = D.setting['speed']
        D.setting['speed'] = max(25, min(50, old + change))
        if D.setting['speed'] == old:
            return f'속도는 이미 {"가장 빠릅니다" if change > 0 else "가장 느립니다"} ({old}).'
        return f'속도를 {old}에서 {D.setting["speed"]}으로 바꿨습니다.'

    def home(self):
        with self.lock:
            if D.state['run']:
                return '주행 중에는 할 수 없습니다. 먼저 멈춰 주세요.'
            self.tracker.home()
            self.status = 'READY'
            return '로봇이 출발점에 있는 것으로 지도를 맞췄습니다.'

    def report(self):
        name = {'READY': '출발 대기', 'DRIVING': '주행 중', 'STOPPED': '정지', 'ARRIVED': '도착'}[self.status]
        place = self.place or '정하지 않음 (마커를 보고 감)'
        done = self.tracker.place / (len(ROUTES['left']) - 1 - SIGN_LEFT) * 100
        where = '갈림길 전' if self.tracker.place < FORK_AT - 20 else '갈림길을 지남'
        text = f'상태: {name} / 목적지: {place} / 속도 설정: {D.setting["speed"]}'
        if self.status == 'READY':
            return text
        text += f' / 위치: 전체 길의 약 {done:.0f}% ({where})'
        if self.status == 'DRIVING':
            rest = max(0, len(ROUTES['left']) - 1 - SIGN_LEFT - self.tracker.place)
            text += f' / 남은 거리 약 {rest:.0f}cm, 약 {rest / (D.setting["speed"] * 0.3):.0f}초'
        return text

    def watch(self):
        """주행이 스스로 끝났는지 지켜본다"""
        while True:
            time.sleep(0.1)
            if self.later and not D.state['run'] and not self.started and not self.thinking and self.model:
                text, self.later = self.later, None
                if self.jobs.acquire(blocking=False):
                    self.thinking = True
                    threading.Thread(target=self.think, args=(text,), daemon=True).start()
            with self.lock:
                if not self.started or D.state['run']:
                    continue
                self.started = False
                why = D.state['text'].replace('정지: ', '')
                if 'STOP' in why and self.tracker.place > FORK_AT - 15:
                    self.status = 'ARRIVED'
                    self.tracker.place = float(len(ROUTES['left']) - 1 - SIGN_LEFT)
                    side = self.side()
                    place = next((p for p, s in PLACES.items() if s == side), '목적지')
                    self.say('assistant', f'{place}에 도착했습니다. STOP 표지판 앞에 멈췄습니다.')
                else:
                    self.status = 'STOPPED'
                    self.say('system', {'STOP 표지판': 'STOP 표지판을 보고 멈췄습니다.',
                                        '노란 선이 안 보임': '노란 선이 안 보여서 출발하지 못했습니다. 로봇을 트랙 가운데에 똑바로 놓아 주세요.',
                                        '노란 선을 놓침': '노란 선을 놓쳐서 멈췄습니다. 로봇을 출발점에 다시 놓아 주세요.',
                                        '브라우저 연결 끊김': '화면 연결이 끊겨서 안전을 위해 멈췄습니다.'}.get(why, '멈췄습니다: ' + why))

    # ---------- 말 알아듣기 ----------
    @staticmethod
    def rules(text):
        """분명한 명령만 알아듣는다. 모르면 None"""
        t = re.sub(r'\s+', '', text.lower())
        if re.search(r'멈춰|멈추|멈출|정지|스톱|스탑|stop|그만|세워|브레이크', t):
            return {'action': 'stop'}
        no = re.search(r'(하|가)지마|안돼|취소', t)
        if no and re.search(r'출발|가지마|주행', t):
            return {'action': 'stop'}
        polite = re.search(r'줄래|줄수|주실|주세요|주라|수있|갈래', t)          # "가줄래?"는 묻는 게 아니라 부탁
        question = not polite and re.search(r'\?|뭐|무엇|어디|왜|누구|언제|어떻게|할까|알려|얼마|몇', t)
        if re.search(r'상태|어디쯤|어디까지|지금어디|어디야|얼마나남|얼마남|몇초|언제도착|속도(가|는)?(알려|몇|얼마)|목적지(가|는)?(어디|알려|뭐)', t):
            return {'action': 'status'}
        if re.search(r'천천히|느리게|속도.*(줄|낮|내려)|감속', t):
            return {'action': 'slower'}
        if re.search(r'빨리|빠르게|속도.*(올|높)|가속', t):
            return {'action': 'faster'}
        if question or no or '싫' in t:
            return None
        t = t.split('말고')[-1]                                   # "집 말고 학교로"
        places = [p for p in PLACES if re.search(WORDS[p], t)]
        go = bool(re.search(r'출발(해|하자|하라|하세요|시켜|할게|!|$)|주행(해|하자|시작)|시작(해|하자|하세요|!|$)|달려|^(가자|고고|go|start)', t))
        if places:                                                # "학교로 가줘"는 바로 출발. "학교" "목적지를 학교로"는 정하기만
            go = go or bool(re.search(r'가(줘|주|줄|자|라|요|야|고싶|보자|봐|세요|$|!|~)|갈래|갈게|갈수|데려|데리고|안내|이동|향해|모셔|태워|등교|귀가|하교|퇴근', t))
        if len(places) == 1:
            return {'action': 'destination', 'place': places[0], 'go': go}
        if len(places) > 1:
            return None
        if re.search(r'목적지.*(변경|바꿔|바꾸|선택)', t):
            return {'action': 'choose'}
        return {'action': 'start'} if go else None

    def ollama(self, path, data=None, wait=5):
        body = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(OLLAMA + path, body, {'Content-Type': 'application/json'})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=wait) as r:
            return json.loads(r.read())

    def llm(self, text, model=None, wait=LLM_WAIT):
        """AI가 문장을 읽고 할 일과 대답을 JSON으로 준다"""
        system = ('너는 노란 선을 따라 달리는 작은 자율주행 로봇의 친절한 한국어 비서다. 사용자의 말을 읽고 action을 하나 고른다.\n'
                  'start=출발, stop=정지, destination=학교나 집으로 가 달라는 말(place에 학교 또는 집), slower=느리게, faster=빠르게, '
                  'status=로봇의 상태나 위치 질문, chat=인사, 질문, 잡담 등 그 밖의 모든 대화.\n'
                  'reply는 자연스러운 한국어 존댓말 1~3문장. chat이면 질문에 실제로 답하고, 모르면 모른다고 한다.\n'
                  '로봇이 아는 것: 카메라로 노란 선을 보고 달린다. 갈림길에서 학교는 왼쪽, 집은 오른쪽이다. '
                  'STOP 표지판 앞에서 멈춘다. 바퀴 회전으로 위치를 재서 지도에 표시한다.')
        examples = [('수업 늦겠다', 'destination', '학교', '학교로 가시겠어요?'),
                    ('이제 움직여', 'start', '', '출발할까요?'),
                    ('안녕 넌 누구야', 'chat', '', '안녕하세요! 저는 학교와 집까지 데려다드리는 자율주행 어시스턴트예요. 어디로 갈까요?'),
                    ('심심해', 'chat', '', '그럼 드라이브 어떠세요? 학교나 집 중에 골라 주시면 제가 달려 볼게요!')]
        messages = [{'role': 'system', 'content': system}]
        talk = [(said, json.dumps({'action': action, 'place': place, 'reply': reply}, ensure_ascii=False))
                for said, action, place, reply in examples]
        with self.lock:
            talk += self.talk[-3:]                              # 바로 앞의 대화 세 번을 기억
        for said, answer in talk:
            messages += [{'role': 'user', 'content': said}, {'role': 'assistant', 'content': answer}]
        messages.append({'role': 'user', 'content': text})
        shape = {'type': 'object', 'required': ['action', 'place', 'reply'], 'properties': {
            'action': {'type': 'string', 'enum': ['start', 'stop', 'destination', 'slower', 'faster', 'status', 'chat']},
            'place': {'type': 'string', 'enum': ['', *PLACES]}, 'reply': {'type': 'string'}}}
        data = {'model': model or self.model, 'messages': messages, 'stream': False, 'format': shape, 'keep_alive': '60m',
                'options': {'temperature': 0.3, 'num_predict': 200, 'num_ctx': 2048}}
        if self.cpu_only:
            data['options']['num_gpu'] = 0
        try:
            answer = self.ollama('/api/chat', data, wait)
        except urllib.error.HTTPError:                          # 이 젯슨의 GPU 메모리 오류면 그 뒤로는 CPU로
            if self.cpu_only:
                raise
            self.cpu_only = True
            data['options']['num_gpu'] = 0
            answer = self.ollama('/api/chat', data, wait)
        answer = json.loads(answer['message']['content'])
        if answer['action'] == 'destination' and answer.get('place') not in PLACES:
            answer['action'] = 'chat'
        return answer

    def connect(self):
        """설치된 AI 모델을 찾아 미리 불러 둔다"""
        try:
            names = [m['name'] for m in self.ollama('/api/tags')['models']]
            found = next((n for want in MODELS for n in names if n.startswith(want)), None)
            if not found:
                return self.say('system', 'AI 모델이 없어 정해진 명령만 알아듣습니다. 터미널에서 ollama pull qwen2.5:1.5b')
            self.loading = True
            self.say('system', f'AI({found})를 불러오는 중입니다. 처음에는 1~3분 걸릴 수 있습니다. 그동안에도 출발과 정지는 됩니다.')
            for self.cpu_only in (False, True):                 # GPU로 안 올라가면 CPU로 다시
                try:
                    began = time.monotonic()
                    data = {'model': found, 'keep_alive': '60m', 'options': {'num_ctx': 2048}}
                    if self.cpu_only:
                        data['options']['num_gpu'] = 0
                    self.ollama('/api/generate', data, 150)
                    print(f'AI 올리기 {time.monotonic() - began:.0f}초, {"CPU" if self.cpu_only else "기본"}', flush=True)
                    began = time.monotonic()
                    self.llm('안녕', found, 120)                 # 긴 설명을 미리 읽혀 두면 다음부터 빨라짐
                    print(f'AI 첫 대답 {time.monotonic() - began:.0f}초', flush=True)
                    break
                except Exception as e:
                    print('AI 불러오기 실패:', e, flush=True)
            else:
                return self.say('system', 'AI를 불러오지 못해 정해진 명령만 알아듣습니다. 출발과 정지는 그대로 됩니다.')
            self.model = found
            self.say('system', f'AI 준비 완료 ({found}). 이제 편하게 말해 보세요.')
        except Exception as e:
            print('AI 연결 실패:', e, flush=True)
            self.say('system', 'AI(Ollama)에 연결하지 못해 정해진 명령만 알아듣습니다. 출발과 정지는 그대로 됩니다.')
        finally:
            self.loading = False

    def hear(self, text):
        self.say('user', text)
        rule = self.rules(text)
        if rule and rule['action'] == 'stop':                   # 정지는 AI를 기다리지 않고 바로
            return self.say('assistant', self.stop(), '즉시')
        t = re.sub(r'\s+', '', text)
        if time.monotonic() - self.ask_start < 30 and re.match(r'^(응|네|예|어|그래|좋아|ㅇㅇ|ㅇㅋ|오케이|ok)', t, re.I):
            self.ask_start = 0.0
            return self.say('assistant', self.start(), '안내')
        self.ask_start = 0.0
        if rule:                                                # 분명한 명령은 AI를 기다리지 않고 바로 함
            return self.act(rule, '바로')
        if D.state['run'] or not self.model:                    # 달리는 중에는 젯슨이 주행에 집중하도록 AI를 쉬게 함
            if D.state['run'] and self.model:
                self.later = text
                return self.say('assistant', '지금은 운전에 집중하고 있어요. 멈추면 바로 답해 드릴게요!', '안내')
            return self.say('assistant', ('AI를 아직 불러오는 중이에요. ' if self.loading else '') +
                            '지금은 "학교로 가줘", "집에 가자", "멈춰", "현재 상태 알려줘"처럼 말해 주세요.', '안내')
        if not self.jobs.acquire(blocking=False):
            return self.say('assistant', '앞의 말을 아직 이해하는 중입니다. 잠시만요.')
        self.thinking = True
        threading.Thread(target=self.think, args=(text,), daemon=True).start()

    def think(self, text):
        asked = len(self.messages)
        try:
            try:
                began = time.monotonic()
                answer, how = self.llm(text), 'AI'
                print(f'AI 대답 {time.monotonic() - began:.1f}초: {answer}', flush=True)
            except Exception as e:
                print('AI 오류:', e, flush=True)
                answer, how = None, '안내'
            with self.lock:
                if D.state['run'] or any(m['how'] in ('즉시', '바로', '버튼') for m in self.messages[asked:]):
                    return                                      # 그 사이 다른 명령이 들어왔으면 낡은 답은 버림
                if answer is None:
                    return self.say('assistant', 'AI 답이 늦어지고 있습니다. 다시 한 번 말해 주세요.', how)
                if answer['action'] == 'chat':
                    self.talk.append((text, json.dumps(answer, ensure_ascii=False)))
                if answer['action'] in ('start', 'stop'):       # AI만 출발이라고 본 말은 한 번 더 물어봄
                    if answer['action'] == 'stop':
                        return self.say('assistant', self.stop(), how)
                    self.ask_start = time.monotonic()
                    return self.say('assistant', '출발할까요? "응"이라고 하면 출발합니다.', how)
                if answer['action'] == 'chat':
                    reply = answer['reply'].strip()
                    if not reply or re.search(r'출발(합|했|하겠)|멈췄|멈춥|정지했|정지합|이동(합|하겠|했)', reply):
                        reply = '네, 말씀해 주세요. 학교나 집 중에 가고 싶은 곳을 말씀하시면 바로 출발할게요.'
                    return self.say('assistant', reply, how)
                if answer['action'] == 'destination':           # AI만 목적지로 본 말도 출발 전에 확인
                    text = self.go_to(answer['place'])
                    if self.place != answer['place'] or self.status == 'ARRIVED':
                        return self.say('assistant', text, how)
                    self.ask_start = time.monotonic()
                    return self.say('assistant', f'{to(self.place)} 출발할까요? "응"이라고 하면 출발합니다.', how)
                self.act(answer, how)
        finally:
            self.thinking = False
            self.jobs.release()

    def act(self, order, how):
        action = order['action']
        if action == 'destination':
            text = self.go_to(order['place'])
            if order.get('go') and not D.state['run']:
                text = self.start()
        else:
            text = {'start': self.start, 'stop': self.stop, 'status': self.report,
                    'slower': lambda: self.speed(-5), 'faster': lambda: self.speed(5),
                    'choose': lambda: '어디로 갈까요? "학교로 가줘" 또는 "집으로 가줘"라고 해주세요.'}[action]()
        self.say('assistant', text, how)

    # ---------- 화면 ----------
    def view(self, since):
        with self.lock:
            side = self.side()
            line, turn = ROUTES[side or 'left'], HEADINGS[side or 'left']
            i = int(min(self.tracker.place, len(line) - 1))
            return {'status': self.status, 'place': self.place, 'side': side, 'speed': D.setting['speed'],
                    'x': round(line[i][0], 1), 'y': round(line[i][1], 1), 'turn': round(math.degrees(turn[i]), 1),
                    'model': self.model, 'loading': self.loading, 'thinking': self.thinking, 'count': len(self.messages),
                    'messages': self.messages[max(0, since):]}


app = App()


class GuideReader(D.SignReader):
    """final_drive의 표지판 읽기에, 목적지로 방향을 정하는 일과 지도 위치 계산을 더한 것"""

    def __init__(self):
        super().__init__()
        self.still_since, self.photo, self.moved_since = 0.0, None, None

    def read(self, image, horizon, look=True):
        direction, signs = super().read(image, horizon, look)
        now, running = time.monotonic(), D.state['run']
        with app.lock:
            if running:
                app.tracker.update(app.wheels.travel, app.side(), now)
                goal = app.tracker.shift()
                if app.tracker.last_corner():
                    goal = LAST_CORNER if app.side() == 'right' else -LAST_CORNER
                D.setting['shift'] = app.tracker.smooth(goal)
                self.still_since, self.photo = now, None
                if app.tracker.before_corner():
                    direction = None                               # 갈림길 전의 코너에서 마커를 잘못 읽어도 무시
                elif look and app.place:
                    left = FORK_AT - 8 - app.tracker.place - D.CAMERA_AHEAD        # 갈림길 바로 앞까지 남은 거리
                    if direction:
                        direction = PLACES[app.place]                              # 마커보다 목적지가 먼저
                    elif left < 25 and app.tracker.place < FORK_AT + 15:
                        direction, self.gap = PLACES[app.place], left
            else:
                D.setting['shift'] = 0
                direction = None
                self.check_moved(image, now)
        if not running and (app.thinking or app.loading):
            time.sleep(0.15)                                    # 서 있을 때 AI가 젯슨을 더 쓰도록 카메라 처리를 쉼
        return direction, signs

    def check_moved(self, image, now):
        """멈춘 뒤 카메라 장면이 완전히 바뀐 채로 있으면, 로봇을 출발점으로 옮긴 것으로 본다"""
        if app.status not in ('STOPPED', 'ARRIVED') or now - self.still_since < 0.8:
            return
        small = cv2.resize(cv2.cvtColor(image[240:], cv2.COLOR_BGR2GRAY), (32, 12)).astype(int)
        if self.photo is None:
            self.photo = small
        elif np.abs(small - self.photo).mean() < 25:
            self.moved_since = None
        elif self.moved_since is None:
            self.moved_since = now
        elif now - self.moved_since > 1.5:
            self.photo = self.moved_since = None
            self.still_since = now
            app.tracker.home()
            app.status = 'READY'
            app.say('system', '로봇이 옮겨져서 출발점으로 다시 맞췄습니다. 출발점에 똑바로 놓고 출발해 주세요.')


def svg_path(line):
    return 'M' + ' L'.join(f'{x:.1f} {y:.1f}' for x, y in line)


PAGE = r'''<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>자율주행 어시스턴트</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10182b;color:#e8edf8;font:15px/1.5 "Malgun Gothic",system-ui,sans-serif;height:100vh;display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:12px;padding:12px}
section{background:#1a2540;border-radius:12px;overflow:hidden;display:flex;flex-direction:column;min-height:0}
h2{font-size:16px;margin:0}header{padding:10px 16px;display:flex;justify-content:space-between;align-items:center;gap:8px;border-bottom:1px solid #2b3a60}
.left{display:grid;grid-template-rows:minmax(0,1.7fr) minmax(0,1fr);gap:12px;min-height:0}
svg{flex:1;min-height:0;width:100%}#cam{flex:1;min-height:0;width:100%;object-fit:contain;background:#0a101f}
.tag{font-size:13px;font-weight:700;padding:3px 12px;border-radius:99px;background:#33456f}.DRIVING{background:#1d6fe0}.STOPPED{background:#c53642}.ARRIVED{background:#1c8a5a}
#log{flex:1;overflow:auto;padding:14px;display:flex;flex-direction:column;gap:10px;min-height:120px}
.m{max-width:86%;padding:9px 13px;border-radius:12px;background:#2a395f;align-self:flex-start;overflow-wrap:anywhere}.m small{display:block;color:#a9b7d8;font-size:12px}
.user{align-self:flex-end;background:#1d5fc4}.user small{color:#d5e4ff}.system{background:none;border:1px solid #6d6335;color:#f3e3a1}
#q{display:flex;flex-wrap:wrap;gap:8px;padding:10px 14px;border-top:1px solid #2b3a60}
button{font:inherit;color:#fff;border:0;cursor:pointer}button:focus-visible,input:focus-visible{outline:3px solid #ffd166;outline-offset:1px}
#q button{background:#33456f;border-radius:99px;padding:6px 14px}#q .b{background:#1d5fc4}#q .r{background:#a92f3a}
form{display:flex;gap:8px;padding:0 14px 12px}input{flex:1;min-width:0;font:inherit;padding:11px 14px;border-radius:9px;border:1px solid #42568a;background:#0f172c;color:#fff}input::placeholder{color:#93a3c8}
form button{background:#1d6fe0;border-radius:9px;padding:0 20px;font-weight:700}
.go{display:grid;grid-template-columns:1fr 1fr;gap:10px;padding:0 14px 14px}.go button{border-radius:11px;padding:14px 6px;font-size:19px;font-weight:700}.go small{display:block;font-size:13px;font-weight:400}
#g{background:#1d5fe0}#s{background:#d8323f}
.dest{cursor:pointer}text{fill:#e8edf8;font-size:9px;font-weight:700;text-anchor:middle}
@media(max-width:760px){body{grid-template-columns:1fr;grid-template-rows:38vh minmax(0,1fr);min-height:640px}.left{grid-template-rows:none;grid-template-columns:1.2fr 1fr}.go button{padding:9px 6px}}
</style>
<div class=left><section><header><h2>목적지 지도</h2><span id=st class=tag>연결 중</span></header>
<svg viewBox="-256 8 192 190" role=img aria-label="트랙 지도">
<g fill=none stroke-linecap=round stroke-linejoin=round><path d="@T" stroke=#f4f0dc stroke-width=25 /><path d="@T" stroke=#26365f stroke-width=22 />
<path d="@T" stroke=#8fb3ff stroke-width=1 stroke-dasharray="3 4"/>
<path id=way stroke=#3fe0a8 stroke-width=3 /></g>
<circle cx=-118 cy=104 r=4 fill=#7cc4ff /><text x=-118 y=128>출발</text><text x=-164 y=196>갈림길</text>
<g class=dest data-t="목적지 @A"><circle id=dl cx=-97 cy=172.5 r=5 fill=#fff /><text x=-88 y=196>@A</text></g>
<g class=dest data-t="목적지 @B"><circle id=dr cx=-230 cy=172.5 r=5 fill=#fff /><text x=-234 y=196>@B</text></g>
<g id=bot><circle r=7 fill=#ffb020 stroke=#10182b stroke-width=1.5 /><path d="M5 0L-3 -3.6L-1.2 0L-3 3.6Z" fill=#10182b /></g></svg></section>
<section><header><h2>카메라</h2><span id=sp></span></header><img id=cam alt="로봇 카메라 화면"></section></div>
<section class=chat><header><div><h2>AI 어시스턴트 대화</h2></div><span id=ai class=tag>AI 준비 중</span></header>
<div id=log role=log aria-live=polite></div>
<div id=q><button class=b>학교로 가줘</button><button class=b>집으로 가줘</button><button>현재 상태 알려줘</button><button class=r>긴급 정지</button><button>속도 줄여줘</button><button>속도 올려줘</button><button id=h>출발점에 놓음</button></div>
<form id=f><input id=i autocomplete=off maxlength=200 aria-label="명령 입력" placeholder="예: 학교로 가줘, 집에 가자, 멈춰"><button>전송</button></form>
<div class=go><button id=g>▶ 출발 (START)<small>자율주행 시작</small></button><button id=s>■ 긴급 정지 (E-STOP)<small>즉시 정지</small></button></div></section>
<script>
const $=i=>document.getElementById(i),ways={left:"@L",right:"@R"},names={READY:'출발 대기',DRIVING:'주행 중',STOPPED:'정지',ARRIVED:'도착'};
let seen=0,busy=false;
const post=(p,b)=>{const c=new AbortController(),k=setTimeout(()=>c.abort(),2500);return fetch(p,{method:'POST',headers:{'X-Lane':'1'},body:b||'',signal:c.signal}).finally(()=>clearTimeout(k))};
const send=async(p,b)=>{try{const r=await post(p,b);if(!r.ok)throw 0}catch(e){note('system','전송하지 못했습니다. 다시 눌러 주세요.')}};
function note(who,text,small){const d=document.createElement('div');d.className='m '+who;d.textContent=text;if(small){const s=document.createElement('small');s.textContent=small;d.append(s)}const w=$('wait');w?$('log').insertBefore(d,w):$('log').append(d);$('log').scrollTop=1e6}
$('q').onclick=e=>{const b=e.target.closest('button');if(b)b.id=='h'?send('/home'):send('/chat',b.textContent)};
$('f').onsubmit=e=>{e.preventDefault();const v=$('i').value.trim();if(v){send('/chat',v);$('i').value=''}};
$('g').onclick=()=>send('/go');$('s').onclick=()=>send('/stop');
document.querySelectorAll('.dest').forEach(g=>g.onclick=()=>send('/chat',g.dataset.t));
let angle=null;
async function alive(){try{const d=await(await post('/alive',String(seen))).json();
 if(d.count<seen){seen=0;$('log').textContent=''}else{for(const m of d.messages)if(m.id>=seen)note(m.who,m.text,({user:'나',system:'안내',assistant:'어시스턴트'})[m.who]+(m.how?' ('+m.how+')':'')+' · '+m.time);seen=d.count}
 $('st').textContent=names[d.status];$('st').className='tag '+d.status;$('sp').textContent='속도 '+d.speed;$('ai').textContent=d.model?'AI '+d.model:d.loading?'AI 불러오는 중':'정해진 명령만';
 $('way').setAttribute('d',d.side?ways[d.side]:'');$('dl').setAttribute('fill',d.side=='left'?'#3fe0a8':'#fff');$('dr').setAttribute('fill',d.side=='right'?'#3fe0a8':'#fff');
 $('bot').setAttribute('transform',`translate(${d.x} ${d.y}) rotate(${d.turn})`);
 let w=$('wait');if(d.thinking&&!w){w=document.createElement('div');w.id='wait';w.className='m';w.textContent='이해하는 중…';$('log').append(w);$('log').scrollTop=1e6}else if(!d.thinking&&w)w.remove();
}catch(e){$('st').textContent='연결 끊김';$('st').className='tag STOPPED'}setTimeout(alive,300)}alive();
let shown=0;const show=()=>{shown=Date.now();$('cam').src='/jpg?'+shown};$('cam').onload=()=>setTimeout(show,250);setInterval(()=>{if(Date.now()-shown>4000)show()},1000);show();
</script></html>'''
_names = {side: place for place, side in PLACES.items()}
PAGE = (PAGE.replace('@T', svg_path(rounded(ROAD + [FORK])[::2]) + f' L{FORK[0]} {FORK[1]} ' + svg_path([ENDS['left'], ENDS['right']]))
        .replace('@L', svg_path(ROUTES['left'][::2])).replace('@R', svg_path(ROUTES['right'][::2]))
        .replace('@A', _names['left']).replace('@B', _names['right']))


class Recorder:
    """달리는 동안의 카메라 화면과 지도를 모아 두었다가, 멈추면 바탕화면에 동영상(drive_시분초)으로 저장한다"""
    FPS = 10

    def loop(self):
        frames, last, end = [], None, 0.0
        while True:
            time.sleep(0.05)
            now, jpg = time.monotonic(), D.state['jpg']
            if D.state['run']:
                end = now + 1.5                                 # 멈춘 뒤 1.5초까지 담음
            if now < end:
                if jpg is not None and jpg is not last and len(frames) < 1500:
                    last = jpg
                    frames.append((now, jpg, app.tracker.place, app.side()))
            elif frames:
                try:
                    if frames[-1][0] - frames[0][0] > 5:
                        self.save(frames)
                except Exception as e:                          # 녹화가 안 돼도 주행에는 영향이 없음
                    print('동영상을 저장하지 못했습니다:', e, flush=True)
                frames = []

    def picture(self, jpg, place, side):
        """왼쪽: 카메라, 오른쪽: 지도와 로봇 위치"""
        spot = lambda q: tuple(int(v) for v in ((q[0] + 240) * 1.45 + 5, (q[1] - 25) * 1.45 + 5))
        chart = np.full((240, 240, 3), 245, np.uint8)
        for line in ROUTES.values():
            cv2.polylines(chart, [np.array([spot(q) for q in line])], False, (60, 60, 60), 22)
        route = ROUTES[side or 'left']
        i = int(min(place, len(route) - 1))
        cv2.polylines(chart, [np.array([spot(q) for q in route[:i + 1]])], False, (0, 200, 255), 4)
        cv2.circle(chart, spot(route[i]), 9, (0, 0, 255), -1)
        return np.hstack([cv2.imdecode(np.frombuffer(jpg, np.uint8), 1), chart])

    def save(self, frames):
        name = f'{D.HOME}/Desktop/drive_{time.strftime("%H%M%S")}'
        for kind, tail in (('mp4v', '.mp4'), ('MJPG', '.avi')):
            film = cv2.VideoWriter(name + tail, cv2.VideoWriter_fourcc(*kind), self.FPS, (560, 240))
            if film.isOpened():
                break
        else:
            raise RuntimeError('동영상 저장 기능이 없습니다')
        i = 0
        for t in np.arange(frames[0][0], frames[-1][0], 1 / self.FPS):
            while i + 1 < len(frames) and frames[i + 1][0] <= t:
                i += 1
            film.write(self.picture(*frames[i][1:]))
        film.release()
        print('동영상 저장:', name + tail, flush=True)


class Web(D.Web):
    def do_GET(self):
        if self.path == '/video':                               # 가장 최근 주행 동영상 받기
            found = glob.glob(D.HOME + '/Desktop/drive_*.mp4') + glob.glob(D.HOME + '/Desktop/drive_*.avi')
            if not found:
                return self.reply('아직 동영상이 없습니다'.encode(), 'text/plain; charset=utf-8', 404)
            newest = max(found, key=os.path.getmtime)
            with open(newest, 'rb') as f:
                body = f.read()
            self.send_response(200)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Disposition', f'attachment; filename="{os.path.basename(newest)}"')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == '/':
            return self.reply(PAGE.encode(), 'text/html; charset=utf-8')
        super().do_GET()

    def do_POST(self):
        if self.headers.get('X-Lane') != '1':
            return self.reply(b'', 'text/plain', 403)
        body = self.rfile.read(min(int(self.headers.get('Content-Length') or 0), 2000)).decode('utf-8', 'replace')
        if self.path == '/alive':
            D.state['page_time'] = time.monotonic()
            answer = app.view(int(body) if body.isdigit() else 0)
            return self.reply(json.dumps(answer, ensure_ascii=False).encode(), 'application/json')
        if self.path == '/stop':
            app.say('assistant', app.stop(), '버튼')
        elif self.path == '/go':
            app.say('assistant', app.start(), '버튼')
        elif self.path == '/home':
            app.say('assistant', app.home(), '버튼')
        elif self.path == '/chat' and body.strip():
            app.hear(body.strip()[:200])
        else:
            return self.reply(b'', 'text/plain', 404)
        self.reply(b'ok', 'text/plain')


def main():
    camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        raise SystemExit('카메라를 열 수 없습니다. final_drive.py 같은 다른 카메라 프로그램을 끄세요.')
    subprocess.run(['pkill', '-INT', '-f', '[m]y_motor/drive_node|[m]y_mapping/wheel_node|[m]y_gyro/drive_node'])
    time.sleep(1.5)
    app.wheels = wheels = D.Wheels()
    wheels.start()
    D.SignReader = GuideReader
    server = ThreadingHTTPServer(('127.0.0.1', D.PORT), Web)
    server.daemon_threads = True
    for job in (server.serve_forever, app.watch, app.connect, Recorder().loop):
        threading.Thread(target=job, daemon=True).start()
    print(f'브라우저에서 열기: http://localhost:{D.PORT}', flush=True)
    try:
        D.drive(camera, wheels)
    except KeyboardInterrupt:
        pass
    finally:
        wheels.alive = False                       # 모터를 멈추고 끝냄
        wheels.join(3)
        camera.release()


if __name__ == '__main__':
    main()
