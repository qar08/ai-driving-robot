# 그래프 노드: 자이로 각도, 목표 각도, PID 오차, PID 출력을 실시간 그래프로 보여준다
# 실행하면 나오는 주소를 브라우저에서 열고, 끝내면 그림과 기록을 저장한다
import csv
import json
import os
import signal
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32

try:
    import matplotlib
    matplotlib.use('Agg')                  # 창 없이 파일로만 저장
    import matplotlib.pyplot as plt
except Exception:
    plt = None

WEB_PORT = 8002
SAVE_DIR = os.path.expanduser('~/Desktop')
LOG_FILE = os.path.join(SAVE_DIR, 'gyro_pid_log.csv')
PLOT_FILE = os.path.join(SAVE_DIR, 'gyro_pid_plot.png')

log = []                                   # [시간, 자이로, 목표, 오차, 출력]
RUN_ID = time.time()


class GraphNode(Node):
    def __init__(self):
        super().__init__('graph_node')
        self.values = {'gyro': None, 'target': 0.0, 'error': 0.0, 'output': 0.0}
        self.start_time = time.monotonic()
        for key, topic in (('gyro', 'gyro_angle'), ('target', 'target_angle'),
                           ('error', 'pid_error'), ('output', 'pid_output')):
            self.create_subscription(Float32, topic, self.make_callback(key), 10)
        self.create_timer(0.05, self.record)

    def make_callback(self, key):
        def callback(msg):
            self.values[key] = msg.data
        return callback

    def record(self):
        v = self.values
        if v['gyro'] is None:
            return
        log.append([round(time.monotonic() - self.start_time, 3), round(v['gyro'], 2),
                    round(v['target'], 2), round(v['error'], 2), round(v['output'], 2)])


class GraphHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith('/data'):
            try:
                start = max(0, int(self.path.split('since=')[1]))
            except (IndexError, ValueError):
                start = 0
            end = len(log)
            start = max(start, end - 3000)
            body = json.dumps({'run': RUN_ID, 'next': end, 'rows': log[start:end]}).encode()
            kind = 'application/json'
        else:
            body = PAGE.encode()
            kind = 'text/html; charset=utf-8'
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def start_graph():
    try:
        server = ThreadingHTTPServer(('0.0.0.0', WEB_PORT), GraphHandler)
    except OSError as e:
        raise SystemExit(f'그래프를 열 수 없습니다. 이미 실행 중인지 확인하세요: {e}')
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(('192.168.137.1', 9))   # 실제 전송 없이 내 주소만 확인
            ip = sock.getsockname()[0]
    except OSError:
        ip = 'localhost'
    print(f'그래프 주소: http://{ip}:{WEB_PORT}', flush=True)


def save_files():
    if not log:
        return
    with open(LOG_FILE, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['시간(초)', 'Gyro', 'Target', 'Error', 'Output'])
        writer.writerows(log)
    print(f'기록 저장: {LOG_FILE}', flush=True)
    if plt is None:
        print('matplotlib이 없어 그림은 저장하지 않았습니다', flush=True)
        return
    t = [row[0] for row in log]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8))
    axes[0].plot(t, [row[2] for row in log], color='#f47230', label='Target')
    axes[0].plot(t, [row[1] for row in log], color='#257de0', label='Gyro')
    axes[0].set_title('GYRO ANGLE / TARGET ANGLE')
    axes[0].set_ylabel('Angle (deg)')
    axes[0].legend(loc='upper right')
    axes[1].plot(t, [row[3] for row in log], color='#008a17')
    axes[1].set_title('PID ERROR')
    axes[1].set_ylabel('Error (deg)')
    axes[2].plot(t, [row[4] for row in log], color='#6a4ce2')
    axes[2].set_title('PID OUTPUT')
    axes[2].set_ylabel('PID Output')
    axes[2].set_xlabel('Time (s)')
    for ax in axes:
        ax.grid(True)
    fig.tight_layout()
    fig.savefig(PLOT_FILE, dpi=150)
    print(f'그래프 저장: {PLOT_FILE}', flush=True)


def main(args=None):
    start_graph()
    rclpy.init(args=args)
    node = GraphNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        save_files()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


PAGE = r'''<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>자이로 PID 그래프</title>
<style>
:root{color-scheme:light;--bg:#f6f6f6;--card:#fff;--ink:#191919;--sub:#666;--grid:#e6e6e6;--s1:#257de0;--s2:#008a17;--s3:#f47230;--s4:#00b894}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111;--card:#191919;--ink:#efefef;--sub:#9c9c9c;--grid:#333;--s1:#338ced;--s2:#0aac23;--s3:#e76624;--s4:#00a888}}
*{box-sizing:border-box}body{margin:0 auto;max-width:1100px;padding:20px;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,"Malgun Gothic",sans-serif}
header{display:flex;flex-wrap:wrap;gap:4px 16px;align-items:baseline;margin-bottom:14px}h1{font-size:20px;margin:0}#state,#cfg{color:var(--sub)}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.card{background:var(--card);border-radius:8px;padding:14px 16px;margin-bottom:12px}
.tiles .card b{display:block;font-size:26px;font-weight:600}.tiles span,.note{color:var(--sub);font-size:13px}
h2{font-size:15px;margin:0}.key{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin:0 5px 0 12px}
svg{display:block;width:100%;height:200px;margin-top:8px}svg text{fill:var(--sub);font-size:12px}
.tip{position:fixed;pointer-events:none;background:var(--card);border:1px solid var(--grid);border-radius:6px;padding:6px 10px;font-size:13px;display:none;white-space:pre}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:3px 8px;border-bottom:1px solid var(--grid)}
@media(max-width:600px){.tiles{grid-template-columns:1fr 1fr}}
</style></head><body>
<header><h1>자이로 PID 그래프</h1><span id="state">연결 중</span><span id="cfg"></span></header>
<div class="tiles"><div class="card"><span>Gyro 각도</span><b id="v1">-</b></div><div class="card"><span>Target 각도</span><b id="v2">-</b></div><div class="card"><span>PID Error</span><b id="v3">-</b></div><div class="card"><span>PID Output</span><b id="v4">-</b></div></div>
<div class="card"><h2 style="margin-top:14px">Gyro Angle / Target Angle (deg)<span class="note"><i class="key" style="background:var(--s1)"></i>Gyro<i class="key" style="background:var(--s3)"></i>Target</span></h2><svg id="c1"></svg>
<h2 style="margin-top:14px">PID Error (deg)<span class="note"></span></h2><svg id="c2"></svg>
<h2 style="margin-top:14px">PID Output<span class="note"></span></h2><svg id="c3"></svg>
<div class="note" style="text-align:center">Time (s)</div></div>
<div class="tip" id="tip"></div>
<script>
const $=i=>document.getElementById(i),SPAN=20;let rows=[],next=0,run=null,hover=null,fails=0;
function draw(id,series,lo,hi,zero){
 const svg=$(id),W=svg.clientWidth,H=svg.clientHeight,L=42,R=14,T=10,B=24;if(!W)return;
 const t1=Math.max(SPAN,rows.length?rows[rows.length-1][0]:0),t0=t1-SPAN,x=t=>L+(t-t0)/SPAN*(W-L-R),y=v=>T+(hi-v)/(hi-lo)*(H-T-B);
 const v=rows.filter(r=>r[0]>=t0);let h='';
 for(let i=0;i<=4;i++){const g=lo+(hi-lo)*i/4;h+=`<line x1="${L}" x2="${W-R}" y1="${y(g)}" y2="${y(g)}" stroke="var(--grid)"/><text x="${L-6}" y="${y(g)+4}" text-anchor="end">${+g.toFixed(1)}</text>`}
 for(let t=Math.ceil(t0/2)*2;t<=t1;t+=2)h+=`<line x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H-B}" stroke="var(--grid)"/><text x="${x(t)}" y="${H-6}" text-anchor="middle">${t}</text>`;
 if(zero)h+=`<line x1="${L}" x2="${W-R}" y1="${y(0)}" y2="${y(0)}" stroke="var(--sub)" stroke-dasharray="5 4"/>`;
 for(const [k,c] of series)h+=`<polyline fill="none" stroke="var(${c})" stroke-width="2" stroke-linejoin="round" points="${v.map(r=>x(r[0]).toFixed(1)+','+y(r[k]).toFixed(1)).join(' ')}"/>`;
 if(hover&&v.length){const t=t0+(hover.x-svg.getBoundingClientRect().left-L)/(W-L-R)*SPAN;const p=v.reduce((a,b)=>Math.abs(b[0]-t)<Math.abs(a[0]-t)?b:a);
  h+=`<line x1="${x(p[0])}" x2="${x(p[0])}" y1="${T}" y2="${H-B}" stroke="var(--sub)"/>`;for(const [k,c] of series)h+=`<circle cx="${x(p[0])}" cy="${y(p[k])}" r="4" fill="var(${c})" stroke="var(--card)" stroke-width="2"/>`;
  const q=$('tip');q.style.display='block';q.textContent=`${p[0].toFixed(1)}초\nGyro ${p[1].toFixed(1)}°\nTarget ${p[2].toFixed(1)}°\nError ${p[3].toFixed(1)}°\nOutput ${p[4].toFixed(1)}`;q.style.left=Math.min(hover.x+14,innerWidth-190)+'px';q.style.top=hover.y+14+'px'}
 svg.innerHTML=h}
function render(){
 const t=rows.length?rows[rows.length-1][0]-SPAN:0,w=rows.filter(r=>r[0]>=t);
 const lim=(ks,min)=>{const m=Math.max(0,...w.flatMap(r=>ks.map(k=>Math.abs(r[k]))));return[1,2,5,10,20,40,60,100,180,360,720,1440].find(a=>a>=m&&a>=min)||Math.ceil(m/360)*360};
 let e=lim([1,2],20);draw('c1',[[2,'--s3'],[1,'--s1']],-e,e,true);e=lim([3],10);draw('c2',[[3,'--s2']],-e,e,true);e=lim([4],10);draw('c3',[[4,'--s4']],-e,e,true);
 const p=rows[rows.length-1];if(p)for(const i of[1,2,3,4])$('v'+i).textContent=p[i].toFixed(1)+(i<4?'°':'')}
async function poll(){
 try{let d=await(await fetch('/data?since='+next)).json();
  if(run!==null&&d.run!==run){rows=[];next=0;run=d.run;return setTimeout(poll,0)}
  run=d.run;next=d.next;rows=rows.concat(d.rows).slice(-3000);fails=0;$('state').textContent=rows.length?'주행 중':'출발 대기 중';render()
 }catch(e){if(++fails>2)$('state').textContent='정지됨 (마지막 기록)'}
 setTimeout(poll,150)}
for(const i of['c1','c2','c3']){$(i).onpointermove=e=>{hover={x:e.clientX,y:e.clientY};render()};$(i).onpointerleave=()=>{hover=null;$('tip').style.display='none';render()}}
addEventListener('resize',render);poll();
</script></body></html>
'''

if __name__ == '__main__':
    main()
