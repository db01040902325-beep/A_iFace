"""Local browser control for unloaded A_iFace ZXZ servo tests.
Python standard library + system lgpio only for hardware output.
Not Cartesian IK, not measured joint angles, not a load-holding controller.
"""
import argparse
import json
import math
import secrets
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

PINS = (17, 27, 22)
CENTER = 1500
STEP_CHOICES = (20, 40, 60, 80, 100)
ACCEL_CHOICES = (10, 20, 25, 40)
IDLE_RESET_S = .25
BURST_CYCLES = 3
POLL_MS = 80

def calibrated_bounds(lo, hi):
    if not 500 <= lo < CENTER < hi <= 2500:
        raise ValueError("Invalid measured endpoints")
    margin = (hi-lo+19)//20
    lo, hi = lo+margin, hi-margin
    if not 600 <= lo <= CENTER <= hi <= 2400:
        raise ValueError("Trimmed endpoints outside bench limits")
    return lo, hi

def target_pulses(x, y, wrist, limits, signs):
    if any(type(v) not in (float,int) or not math.isfinite(v) or not -1 <= v <= 1
           for v in (x,y,wrist)):
        raise ValueError("Coordinates must be finite in -1..1")
    # Relative direction demo: base yaw, elevation and illustrative wrist compensation.
    values = (max(-1.,min(1.,wrist-.5*x)), y, x)
    out = []
    for v, (lo,hi), sign in zip(values,limits,signs):
        v *= sign
        out.append(round(CENTER+v*(hi-CENTER if v >= 0 else CENTER-lo)))
    return out

def slew(previous, goal, step=80):
    if step not in STEP_CHOICES:
        raise ValueError('Invalid slew step')
    return previous+max(-step,min(step,goal-previous))

def smooth_step(previous, goal, velocity, step=100, accel=25):
    """Discrete PWM command profile; velocity is signed us per update, not measured motion."""
    if step not in STEP_CHOICES or accel not in ACCEL_CHOICES:
        raise ValueError('Invalid motion profile')
    error = goal-previous
    if error == 0:
        return previous,0
    sign = 1 if error > 0 else -1
    if velocity*sign < 0:
        # Never continue away from a new target. Insert a zero-command step before reversing.
        return previous,0
    # Find the largest speed whose discrete braking distance fits the remaining error.
    def stopping_distance(speed):
        return sum(range(speed,0,-accel))
    speed = min(step,abs(velocity)+accel,abs(error))
    while speed > 0 and stopping_distance(speed) > abs(error):
        speed -= 1
    delta = sign*speed
    return previous+delta,delta

class Controller:
    def __init__(self, limits, signs, gpio=None, handle=None, step=80, accel=25):
        if step not in STEP_CHOICES or accel not in ACCEL_CHOICES:
            raise ValueError('Invalid motion profile')
        self.step = step
        self.accel = accel
        self.limits, self.signs = limits, signs
        self.gpio, self.handle = gpio, handle
        self.current = [CENTER]*3
        self.goal = [CENTER]*3
        self.velocity = [0]*3
        self.last_update = None
        self.armed = False
        self.fault = False

    def state(self):
        return dict(armed=self.armed, fault=self.fault, hardware=self.gpio is not None,
                    current=self.current, goal=self.goal, limits=self.limits, step=self.step, accel=self.accel)

    def reset_motion(self):
        self.velocity = [0]*3
        self.last_update = None

    def move(self,x,y,wrist):
        if not self.armed or self.fault:
            raise ValueError("Output not armed")
        self.goal = target_pulses(x,y,wrist,self.limits,self.signs)
        if self.gpio is not None and any(self.gpio.tx_busy(self.handle,p,self.gpio.TX_PWM) for p in PINS):
            return self.state()
        now = time.monotonic()
        if self.last_update is not None and now-self.last_update < .06:
            return self.state()
        if self.last_update is None or now-self.last_update > IDLE_RESET_S:
            self.velocity = [0]*3
        planned = [smooth_step(old,goal,v,self.step,self.accel)
                   for old,goal,v in zip(self.current,self.goal,self.velocity)]
        steps = [p[0] for p in planned]
        try:
            if self.gpio is not None:
                for p,us in zip(PINS,steps):
                    rc=self.gpio.tx_pulse(self.handle,p,us,20000-us,0,BURST_CYCLES)
                    if rc < 0:
                        raise RuntimeError("PWM rejected")
            self.current = steps
            self.velocity = [p[1] for p in planned]
            self.last_update = now
        except Exception:
            self.armed = False
            self.fault = True
            self.reset_motion()
            raise
        return self.state()

PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A_iFace | ZXZ Control</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#111827;color:#e5e7eb;font:16px system-ui,sans-serif}
main{max-width:860px;margin:auto;padding:24px}h1{font-size:25px;margin:0 0 8px}
p{color:#a8b4c5;line-height:1.5}section{background:#1c2637;border:1px solid #354155;border-radius:14px;padding:18px;margin:16px 0}
#pad{display:block;width:100%;max-height:52vh;touch-action:none;user-select:none;background:#101827;border:1px solid #475569;border-radius:10px}
.buttons{display:flex;gap:10px;flex-wrap:wrap}button{font:inherit;font-weight:600;color:#fff;background:#315eae;border:0;border-radius:8px;padding:12px 16px;cursor:pointer}
button.stop{background:#a43340}button.secondary{background:#3d4a61}button:disabled{opacity:.45;cursor:default}
input{width:100%;accent-color:#60a5fa;touch-action:none}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.stats div{background:#111827;padding:12px;border-radius:8px;min-width:0}.stats b{display:block;font-size:20px;margin:8px 0}
small{color:#a8b4c5}#status{font-weight:600;color:#fbbf24}#note{min-height:1.5em;font-size:14px}
</style></head><body><main>
<h1>A_iFace / ZXZ 웹 제어</h1><div id="status">연결 확인 중</div>
<p>고정 기준에서 방향을 제어하는 무부하 시험입니다. 표시값은 실제 위치가 아닌 PWM 명령입니다.</p>
<section><div class="buttons"><button id="arm">출력 활성화</button><button id="stop" class="stop">출력 정지</button>
<button id="center" class="secondary">중앙 복귀 (누르고 유지)</button></div>
<p>점 또는 화면을 누른 채 끌어 움직이세요. 손을 떼면 새 PWM 명령이 중단됩니다.</p>
<svg id="pad" viewBox="0 0 600 360" role="img" aria-label="로봇팔 방향 제어 영역">
<defs><pattern id="grid" width="30" height="30" patternUnits="userSpaceOnUse"><path d="M30 0H0V30" fill="none" stroke="#334155" stroke-width="1"/></pattern></defs>
<rect x="0" y="0" width="600" height="360" fill="url(#grid)"/>
<path d="M300 0V360M0 180H600" stroke="#64748b" stroke-dasharray="6 6"/>
<g fill="#b9c8df" font-size="14"><text x="300" y="22" text-anchor="middle">위</text><text x="300" y="348" text-anchor="middle">아래</text><text x="10" y="172">좌</text><text x="590" y="172" text-anchor="end">우</text></g>
<line id="ray" x1="300" y1="180" x2="300" y2="180" stroke="#60a5fa" stroke-width="2"/>
<circle id="dot" cx="300" cy="180" r="12" fill="#60a5fa" stroke="#dbeafe" stroke-width="2"/></svg>
<p>목표 방향: <span id="xy">0.00 / 0.00</span></p>
<label for="wrist">1번 말단 회전 보정 (누르고 조절)</label><input id="wrist" type="range" min="-1" max="1" step=".01" value="0">
</section><section><div class="stats" id="stats"></div><p id="note"></p></section>
<p>실제 비상 정지는 외부 모터 전원 차단으로 하세요. 링크와 서보 혼을 분리한 상태에서만 사용하세요.</p>
</main><script>
const token="__TOKEN__", pad=document.querySelector('#pad'), wrist=document.querySelector('#wrist');
const dot=document.querySelector('#dot'), ray=document.querySelector('#ray'), note=document.querySelector('#note');
let x=0,y=0,armed=false,active=null,busy=false,epoch=0,last=null;
const clamp=v=>Math.max(-1,Math.min(1,v));
function draw(){const a=300+280*x,b=180-160*y;dot.setAttribute('cx',a);dot.setAttribute('cy',b);ray.setAttribute('x2',a);ray.setAttribute('y2',b);document.querySelector('#xy').textContent=x.toFixed(2)+' / '+y.toFixed(2)}
function show(s){last=s;armed=s.armed&&!s.fault;
 document.querySelector('#status').textContent=(s.hardware?'실제 출력 시험':'시뮬레이션')+' | '+(s.fault?'오류 — 서버 재시작 필요':armed?'활성화':'정지')+' | 최대 '+s.step+' μs/step · 가속 '+s.accel;
 document.querySelector('#arm').disabled=armed||s.fault;
 document.querySelector('#stats').innerHTML=s.current.map((v,i)=>'<div><small>'+['1번 상단 Z','2번 중간 X','3번 하단 Z'][i]+'</small><b>'+v+' μs</b><small>목표 '+s.goal[i]+'<br>범위 '+s.limits[i].join('–')+'</small></div>').join('');
}
async function api(path,body){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-AIFace-Token':token},body:JSON.stringify(body),cache:'no-store'});if(!r.ok)throw Error(await r.text());return r.json()}
function release(){active=null;epoch++}
async function send(){if(!armed||!active||busy||document.hidden)return;busy=true;const e=epoch;
 try{const s=await api('/move',{x,y,wrist:Number(wrist.value)});if(e===epoch)show(s);}
 catch(err){release();armed=false;note.textContent=String(err);document.querySelector('#status').textContent='연결 또는 출력 오류 — 외부 전원 확인';}
 finally{busy=false}
}
function point(e){const p=pad.createSVGPoint();p.x=e.clientX;p.y=e.clientY;const q=p.matrixTransform(pad.getScreenCTM().inverse());x=clamp((q.x-300)/280);y=clamp((180-q.y)/160);draw()}
function begin(e,kind){if(!armed||active!==null)return false;active=kind;epoch++;e.currentTarget.setPointerCapture(e.pointerId);return true}
pad.onpointerdown=e=>{if(begin(e,'pad')){point(e);send()}};
pad.onpointermove=e=>{if(active==='pad'&&pad.hasPointerCapture(e.pointerId))point(e)};
wrist.onpointerdown=e=>{begin(e,'wrist')};wrist.oninput=()=>{if(active==='wrist')send()};
const center=document.querySelector('#center');center.onpointerdown=e=>{if(begin(e,'center')){x=y=0;wrist.value=0;draw();send()}};
for(const el of [pad,wrist,center]){el.addEventListener('pointerup',release);el.addEventListener('pointercancel',release);el.addEventListener('lostpointercapture',release)}
window.addEventListener('blur',release);document.addEventListener('visibilitychange',release);
document.querySelector('#arm').onclick=async()=>{try{release();show(await api('/arm',{}));note.textContent='누른 상태에서만 새로운 명령을 보냅니다.'}catch(e){note.textContent=String(e)}};
document.querySelector('#stop').onclick=async()=>{release();armed=false;try{show(await api('/stop',{}));note.textContent='새 PWM 출력 정지. 기존 유한 펄스는 최대 약 0.06초 후 종료됩니다.'}catch(e){note.textContent='정지 응답 실패 — 외부 전원을 차단하세요.'}};
setInterval(send,__POLL_MS__);
fetch('/state',{cache:'no-store'}).then(r=>r.json()).then(show).catch(e=>{note.textContent=String(e)});
draw();
</script></body></html>"""

def handler_for(controller, port):
    token = secrets.token_urlsafe(24)
    origin = f"http://127.0.0.1:{port}"
    page = PAGE.replace("__TOKEN__",token).replace("__POLL_MS__",str(POLL_MS)).encode("utf-8")
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(2)
        def log_message(self,fmt,*args):
            pass
        def reply(self,code,data,kind="application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Frame-Options","DENY")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers()
            self.wfile.write(data)
        def js(self,code,obj):
            self.reply(code,json.dumps(obj,ensure_ascii=False).encode("utf-8"))
        def host_ok(self):
            return self.headers.get("Host") == f"127.0.0.1:{port}"
        def do_GET(self):
            if not self.host_ok():
                return self.js(403,{"error":"local host only"})
            if self.path == "/":
                return self.reply(200,page,"text/html; charset=utf-8")
            if self.path == "/state":
                return self.js(200,controller.state())
            self.js(404,{"error":"not found"})
        def do_POST(self):
            if (not self.host_ok() or self.headers.get("Origin") != origin
                    or not secrets.compare_digest(self.headers.get("X-AIFace-Token",""),token)):
                return self.js(403,{"error":"local authorized page only"})
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 1 <= n <= 512 or self.headers.get("Content-Type") != "application/json":
                    raise ValueError("Invalid request")
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict):
                    raise ValueError("Invalid data")
                if self.path == "/arm":
                    if controller.fault:
                        raise ValueError("Restart after hardware fault")
                    controller.reset_motion()
                    controller.armed=True
                elif self.path == "/stop":
                    controller.armed=False
                    controller.reset_motion()
                elif self.path == "/move":
                    return self.js(200,controller.move(data["x"],data["y"],data["wrist"]))
                else:
                    return self.js(404,{"error":"not found"})
                self.js(200,controller.state())
            except (ValueError,KeyError,TypeError) as exc:
                self.js(400,{"error":str(exc)})
            except Exception:
                controller.armed=False
                controller.fault=True
                self.js(500,{"error":"Output fault; switch servo power OFF"})
    return Handler

def self_test():
    lim=[(1450,1550)]*3
    assert target_pulses(0,0,0,lim,[1,1,1]) == [1500]*3
    assert target_pulses(1,1,0,lim,[1,1,1]) == [1475,1550,1550]
    assert target_pulses(-1,-1,0,lim,[1,1,-1]) == [1525,1450,1550]
    assert target_pulses(1,0,-1,lim,[1,1,1]) == [1450,1500,1550]
    assert calibrated_bounds(500,2500) == (600,2400)
    assert slew(1500,2400)==1580 and slew(1500,600)==1420
    assert slew(1500,2400,20)==1520 and slew(1500,600,100)==1400
    assert slew(2380,2400,100)==2400 and slew(620,600,100)==600
    for step in STEP_CHOICES:
        for goal in (600,1500,2400):
            v=1500
            for _ in range(100):
                n=slew(v,goal,step)
                assert min(v,goal)<=n<=max(v,goal) and abs(n-v)<=step
                v=n
            assert v==goal
    assert slew(1500,1510)==1510
    for cap in STEP_CHOICES:
        for accel in ACCEL_CHOICES:
            for goal in (600,1499,1500,1501,2400):
                pos,vel=1500,0
                for _ in range(200):
                    new,v=smooth_step(pos,goal,vel,cap,accel)
                    assert min(pos,goal)<=new<=max(pos,goal)
                    assert abs(v)<=cap and abs(v)<=abs(vel)+accel
                    assert v==new-pos
                    pos,vel=new,v
                    if pos==goal:
                        break
                assert pos==goal
    assert smooth_step(1500,2400,0,100,25)==(1525,25)
    assert smooth_step(1600,600,100,100,25)==(1600,0)
    assert smooth_step(1600,600,0,100,25)==(1575,-25)
    c=Controller(lim,[1,1,1])
    try:
        c.move(1,1,0)
    except ValueError:
        pass
    else:
        raise AssertionError("Unarmed move accepted")
    c.armed=True
    assert c.move(1,1,0)["current"] == [1475,1525,1525]
    c.reset_motion()
    assert c.velocity == [0,0,0] and c.last_update is None
    slow=Controller(lim,[1,1,1],step=20)
    slow.armed=True
    assert slow.move(1,1,0)["current"] == [1480,1520,1520]
    try:
        c.move(float("nan"),0,0)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid coordinate accepted")
    print("WEB self-test PASS (no GPIO)")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8080)
    p.add_argument("--chip",type=int,default=0)
    p.add_argument("--span-us",type=int,choices=range(50,451,50),default=50)
    p.add_argument("--calibrated-us",type=int,nargs=6,metavar="US")
    p.add_argument("--directions",type=int,nargs=3,choices=(-1,1),default=[1,1,1])
    p.add_argument("--step-us",type=int,choices=STEP_CHOICES,default=80,
                   help="Max PWM command increment per accepted update; not actual motor speed")
    p.add_argument("--accel-us",type=int,choices=ACCEL_CHOICES,default=25,
                   help="PWM step acceleration/braking increment per accepted update")
    p.add_argument("--enable-output",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    if not 1024<=a.port<=65535 or a.chip<0:
        p.error("Invalid port or GPIO chip")
    try:
        limits=([calibrated_bounds(*a.calibrated_us[i:i+2]) for i in (0,2,4)]
                if a.calibrated_us else [(1500-a.span_us,1500+a.span_us)]*3)
    except ValueError as exc:
        p.error(str(exc))
    if a.enable_output and input("All horns/links removed, each selected range individually verified, supply/wiring and cutoff verified? Type YES: ")!="YES":
        return
    h=None
    claimed=[]
    gpio=None
    try:
        if a.enable_output:
            import lgpio as gpio
            h=gpio.gpiochip_open(a.chip)
            for pin in PINS:
                gpio.gpio_claim_output(h,pin,0)
                claimed.append(pin)
        c=Controller(limits,a.directions,gpio,h,a.step_us,a.accel_us)
        with HTTPServer(("127.0.0.1",a.port),handler_for(c,a.port)) as server:
            print(f"Open http://127.0.0.1:{a.port} | {'BENCH' if a.enable_output else 'DRY RUN'} | {limits} | step={a.step_us} us, accel={a.accel_us} us, request period={POLL_MS} ms",flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if h is not None:
            try:
                for pin in claimed:
                    try:
                        gpio.gpio_free(h,pin)
                    except Exception:
                        pass
            finally:
                gpio.gpiochip_close(h)
        print("Stopped. Switch external servo power OFF.",flush=True)

if __name__=="__main__":
    main()
