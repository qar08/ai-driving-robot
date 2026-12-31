# YOLO용 사진 찍기: 젯슨에서 실행(▶)하고, 노트북의 Chrome이나 Edge로 http://localhost:8000 을 연다
# 스페이스바 = 사진 저장, Z = 방금 찍은 사진 지우기. 끝내기: 터미널에서 Ctrl+C
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

FOLDER = Path.home() / 'Desktop' / 'yolo_images'     # 젯슨에 저장되는 곳
WIDTH, HEIGHT = 640, 480
PORT = 8000

lock = threading.Lock()
state = {'frame': None, 'time': 0.0}

PAGE = '''<!doctype html><meta charset=utf-8><title>YOLO 사진 찍기</title>
<style>body{font-family:sans-serif;text-align:center;background:#222;color:#fff;margin:16px}
img{width:640px;max-width:95%;border:6px solid #222}img.on{border-color:#2f6}
button{font-size:22px;padding:12px 28px;margin:10px;border:0;border-radius:10px;background:#2a8f3c;color:#fff}
#z{background:#555}#m{font-size:22px}</style>
<h2 id=c>0장</h2><img id=v><p id=m>스페이스바를 누르면 저장됩니다</p>
<button id=f>노트북에도 저장할 폴더 고르기</button><button id=s>찍기 (스페이스바)</button><button id=z>방금 사진 지우기 (Z)</button>
<script>
const $=i=>document.getElementById(i);let folder=null,busy=false;
const post=p=>fetch(p,{method:'POST',headers:{'X-Yolo':'1'}});
const show=()=>{$('v').src='/jpg?'+Date.now()};
$('v').onload=()=>setTimeout(show,60);$('v').onerror=()=>setTimeout(show,1000);show();
const count=async()=>{$('c').textContent=(await (await fetch('/count')).text())+'장'};count();
$('f').onclick=async()=>{$('f').blur();
 if(!window.showDirectoryPicker){$('m').textContent='이 화면에서는 안 됩니다. Chrome이나 Edge로 열어 주세요';return}
 try{folder=await showDirectoryPicker({mode:'readwrite',startIn:'desktop'});$('f').textContent='노트북 저장: '+folder.name}catch(e){if(e.name!='AbortError')$('m').textContent='폴더 열기 실패: '+e.message}};
async function shoot(){if(busy)return;busy=true;
 try{const r=await post('/shoot');if(!r.ok)throw Error(await r.text());
  const name=r.headers.get('X-Name'),data=await r.blob();let where='젯슨';
  if(folder){const h=await folder.getFileHandle(name,{create:true}),w=await h.createWritable();await w.write(data);await w.close();where='젯슨 + 노트북'}
  $('m').textContent=name+' 저장됨 ('+where+')';$('v').className='on';setTimeout(()=>$('v').className='',150)}
 catch(e){$('m').textContent='저장 실패: '+e.message}
 busy=false;count()}
async function undo(){if(busy)return;busy=true;
 try{const r=await (await post('/undo')).json();
  if(r.name&&folder){try{await folder.removeEntry(r.name)}catch(e){}}
  $('m').textContent=r.name?r.name+' 지움':'이번에 찍은 사진이 없습니다'}
 catch(e){$('m').textContent='지우기 실패: '+e.message}
 busy=false;count()}
$('s').onclick=()=>{$('s').blur();shoot()};$('z').onclick=()=>{$('z').blur();undo()};
addEventListener('keydown',e=>{if(e.code=='Space'){e.preventDefault();if(!e.repeat)shoot()}if(e.code=='KeyZ'&&!e.repeat)undo()});
</script>'''

taken = []      # 이번 실행에서 찍은 파일들


def next_path():
    used = [int(m[1]) for p in FOLDER.glob('img_*.jpg') if (m := re.fullmatch(r'img_(\d+)\.jpg', p.name))]
    return FOLDER / f'img_{max(used, default=0) + 1:04d}.jpg'


class Web(BaseHTTPRequestHandler):
    def reply(self, body, kind='text/plain; charset=utf-8', code=200, name=None):
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        if name:
            self.send_header('X-Name', name)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith('/jpg'):
            frame = state['frame']
            if frame is None:
                return self.reply(b'', code=503)
            self.reply(cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 50])[1].tobytes(), 'image/jpeg')
        elif self.path == '/count':
            self.reply(str(len(list(FOLDER.glob('img_*.jpg')))).encode())
        else:
            self.reply(PAGE.encode(), 'text/html; charset=utf-8')

    def do_POST(self):
        if self.headers.get('X-Yolo') != '1':
            return self.reply(b'', code=403)
        with lock:
            if self.path == '/shoot':
                if state['frame'] is None or time.monotonic() - state['time'] > 1:
                    return self.reply('카메라 화면이 멈췄습니다'.encode(), code=503)
                data = cv2.imencode('.jpg', state['frame'], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
                path = next_path()
                path.write_bytes(data)
                taken.append(path)
                print('저장:', path, flush=True)
                self.reply(data, 'image/jpeg', name=path.name)
            elif self.path == '/undo':
                path = taken.pop() if taken else None
                if path:
                    path.unlink(missing_ok=True)
                    print('지움:', path, flush=True)
                self.reply(json.dumps({'name': path.name if path else None}).encode(), 'application/json')
            else:
                self.reply(b'', code=404)

    def log_message(self, *args):
        pass


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        raise SystemExit('카메라를 열 수 없습니다. 주행 프로그램 등 카메라를 쓰는 다른 프로그램을 끄세요.')
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Web)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f'Chrome이나 Edge에서 열기: http://localhost:{PORT}')
    print(f'사진 저장 위치: {FOLDER}', flush=True)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit('카메라에서 사진을 받지 못했습니다.')
            state['frame'], state['time'] = frame, time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()


if __name__ == '__main__':
    main()
