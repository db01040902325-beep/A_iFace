"""ZXZ three-axis face-direction preview and opt-in unloaded multi-servo test.

Motor numbers are physical, top to bottom: 1=local Z, 2=local X, 3=base Z.
This is a relative directional experiment, not calibrated position IK.
Never run hardware output at boot or with arm links / phone attached.
Assume base +Z up, +Y toward face, +X image right, fixed level camera.
"""
import argparse
from math import atan2, cos, degrees, hypot, isfinite, radians, sin, tan
from pathlib import Path
import time

PINS = {1: 17, 2: 27, 3: 22}
LIMIT_DEG = 25.0
BENCH_SPANS_US = (50, 100, 150, 200)

def matmul(a, b):
    return tuple(tuple(sum(a[i][k]*b[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))

def rz(a):
    c,s = cos(a),sin(a)
    return ((c,-s,0),(s,c,0),(0,0,1))

def rx(a):
    c,s = cos(a),sin(a)
    return ((1,0,0),(0,c,-s),(0,s,c))

def zxz_rotation(motor_deg):
    """Orientation of top frame, assuming zero joint offsets in reference pose."""
    m1,m2,m3 = map(radians,motor_deg)
    return matmul(matmul(rz(m3),rx(m2)),rz(m1))

def direction_targets(cx, cy, head_yaw_deg, width, height, hfov_deg=60.0):
    """Illustrative motor targets before reference subtraction and limits."""
    if not all(isfinite(v) for v in (cx,cy,head_yaw_deg,width,height,hfov_deg)):
        raise ValueError('Nonfinite observation')
    if not (0 < cx < 1 and 0 < cy < 1 and width > 0 and height > 0 and 30 <= hfov_deg <= 110):
        raise ValueError('Invalid camera geometry')
    focal = width/(2*tan(radians(hfov_deg/2)))
    x = (cx-.5)*width/focal
    z = (.5-cy)*height/focal
    # Top local Z reacts to head yaw; middle X to elevation; base Z to azimuth.
    # Top sign is only an illustrative convention pending physical calibration.
    return (head_yaw_deg, degrees(atan2(z,hypot(1.,x))), -degrees(atan2(x,1.)))

def relative_targets(raw, reference):
    return tuple(max(-LIMIT_DEG,min(LIMIT_DEG,(a-b+180)%360-180))
                 for a,b in zip(raw,reference))

def bench_pulse(angle, direction, previous, gain=8., span_us=50):
    """Bounded relative PWM demo; not calibrated physical degrees."""
    if (span_us not in BENCH_SPANS_US or direction not in (-1,1)
            or not isfinite(angle) or not 1500-span_us <= previous <= 1500+span_us
            or not 2 <= gain <= 8):
        raise ValueError("Invalid bench command")
    goal = 1500 + max(-span_us,min(span_us,round(gain*direction*angle)))
    return max(previous-10,min(previous+10,goal))


def motor_selection(motor, direction, motors, directions, enabled):
    if motors is not None or directions is not None:
        if motor is not None or direction is not None or not motors or not directions:
            raise ValueError('Use --motors and --directions together, or the single-motor options')
        if len(motors) != len(directions) or len(set(motors)) != len(motors):
            raise ValueError('Require one direction per unique motor')
        return dict(zip(motors,directions))
    if enabled and (motor is None or direction is None):
        raise ValueError('Hardware output requires explicit motor numbers and directions')
    return {} if motor is None or direction is None else {motor:direction}


def self_test():
    assert direction_targets(.5,.5,0,640,480) == (0,0,0)
    assert direction_targets(.7,.5,0,640,480)[2] < 0
    assert direction_targets(.3,.5,0,640,480)[2] > 0
    assert direction_targets(.5,.3,0,640,480)[1] > 0
    assert direction_targets(.5,.7,0,640,480)[1] < 0
    assert direction_targets(.5,.5,10,640,480)[0] == 10
    assert relative_targets((50,-50,0),(0,0,0)) == (25,-25,0)
    assert zxz_rotation((0,0,0)) == ((1,0,0),(0,1,0),(0,0,1))
    for a,b in zip(zxz_rotation((0,0,90)),rz(radians(90))):
        assert all(abs(x-y)<1e-9 for x,y in zip(a,b))
    assert bench_pulse(25,1,1500) == 1510
    assert bench_pulse(25,-1,1500) == 1490
    assert bench_pulse(100,1,1550) == 1550
    assert bench_pulse(-100,1,1450) == 1450
    assert bench_pulse(2,1,1500,2) == 1504
    assert bench_pulse(2,1,1500,8) == 1510
    assert bench_pulse(6.25,1,1540,8) == 1550
    assert bench_pulse(-6.25,1,1460,8) == 1450
    assert motor_selection(3,-1,None,None,True) == {3:-1}
    assert motor_selection(None,None,[1,2,3],[1,-1,1],True) == {1:1,2:-1,3:1}
    assert motor_selection(None,None,None,None,False) == {}
    for bad in ((None,None,[1,1],[1,-1],True),(None,None,[1,2],[1],True),(1,1,[2],[1],True),(None,None,None,None,True)):
        try:
            motor_selection(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid selection accepted')
    for span in BENCH_SPANS_US:
        assert bench_pulse(100,1,1500+span-5,8,span) == 1500+span
        assert bench_pulse(-100,1,1500-span+5,8,span) == 1500-span
        assert bench_pulse(25,1,1500,8,span) == 1510
        assert bench_pulse(25,-1,1500,8,span) == 1490
    try:
        bench_pulse(10,1,1500,8,250)
    except ValueError:
        pass
    else:
        raise AssertionError('Unsupported span accepted')
    print('ZXZ self-test PASS (41 checks; no GPIO)',flush=True)

def preview_frame(cv2, np, frame, obs, status, faces, distance, target,
                  selected, previous, mode, span, gain, fps):
    """Display camera observations and command values, never measured servo angles."""
    img = frame.copy()
    height,width = img.shape[:2]
    tracking = status.startswith('TRACK_')
    color = (85,220,130) if tracking else (0,190,255)
    cv2.drawMarker(img,(width//2,height//2),(210,210,210),cv2.MARKER_CROSS,24,1)
    if obs is not None:
        x,y = round(obs.cx*width),round(obs.cy*height)
        cv2.line(img,(width//2,height//2),(x,y),color,2)
        cv2.circle(img,(x,y),8,color,2)
        cv2.circle(img,(x,y),3,color,-1)
        cv2.putText(img,'FACE',(max(5,x-22),max(20,y-15)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    panel=np.full((height,350,3),(29,25,21),dtype=np.uint8)
    def label(text,x,y,scale=.48,col=(225,225,225),thick=1):
        cv2.putText(panel,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,col,thick,cv2.LINE_AA)
    label('A_iFace | ZXZ FACE FOLLOW',12,29,.63,(255,235,190),1)
    label('MOTORS OFF / DRY RUN' if mode=='DRY_RUN' else 'UNLOADED PWM BENCH',12,57,.55,color)
    label(status,12,83,.48,color)
    label(f'Faces: {faces}   FPS: {fps:.1f}',12,110)
    label('Distance: --' if distance is None else f'Distance: {distance*100:.1f} cm (est.)',12,135)
    label('Head yaw: --' if obs is None else f'Head yaw: {obs.yaw_deg:+.1f} deg',12,159)
    for i,name in enumerate(('M1 TOP Z','M2 MID X','M3 BASE Z')):
        m=i+1
        y=193+i*74
        angle=None if target is None else target[i]
        label(name,12,y,.53)
        label('--' if angle is None else f'{angle:+.1f} deg target',148,y,.48)
        cv2.line(panel,(16,y+15),(334,y+15),(75,75,75),4)
        cv2.line(panel,(175,y+7),(175,y+23),(140,140,140),1)
        if angle is not None:
            end=175+round(155*max(-1,min(1,angle/LIMIT_DEG)))
            cv2.line(panel,(175,y+15),(end,y+15),color,5)
        if mode=='BENCH' and m in selected:
            val=f'Last PWM: {previous[m]} us (command)'
        elif mode=='DRY_RUN' and angle is not None:
            us=1500+max(-span,min(span,round(gain*angle)))
            val=f'PWM goal: {us} us (virtual + sign)'
        else:
            val='PWM: not sent'
        label(val,12,y+40,.43,(175,180,190))
    label('Q / ESC: exit | no angle feedback',12,height-17,.43)
    return np.hstack((img,panel))


class WebPreview:
    """Read-only local preview. No Qt windows and no GPIO access from HTTP."""
    def __init__(self, port):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread, Lock
        self.lock=Lock()
        self.frame=None
        self.stamp=0.
        owner=self
        host=f'127.0.0.1:{port}'
        page="""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>A_iFace | Face tracking</title>
<style>body{margin:0;background:#111827;color:#e5e7eb;font:16px system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:24px}img{width:100%;height:auto;display:block;border-radius:10px}
#status{color:#fbbf24;padding:10px 0}p{color:#a8b4c5}</style>
<main><h1>A_iFace | 얼굴 추적</h1><div id="status">영상 연결 중</div>
<img id="frame" alt="실시간 얼굴 추적 영상 및 모터 명령">
<p>모터 값은 측정값이 아닌 명령값입니다. 종료는 터미널에서 Ctrl+C를 누르세요.</p>
</main><script>
const img=document.getElementById('frame'),status=document.getElementById('status');
let url=null;
async function refresh(){
  try{
    const r=await fetch('/frame.jpg',{cache:'no-store',signal:AbortSignal.timeout(1500)});
    if(!r.ok)throw Error('no fresh frame');
    const next=URL.createObjectURL(await r.blob());
    img.src=next;img.hidden=false;
    if(url)URL.revokeObjectURL(url);
    url=next;status.textContent='실시간 영상 연결됨';
  }catch(e){img.hidden=true;status.textContent='새 영상 없음 — 터미널 확인';}
  setTimeout(refresh,100);
}
refresh();
</script></html>""".encode('utf-8')
        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                super().setup()
                self.connection.settimeout(1)
            def log_message(self,*args):
                pass
            def do_GET(self):
                if self.headers.get('Host')!=host:
                    self.send_error(403)
                    return
                if self.path=='/':
                    data,kind=page,'text/html; charset=utf-8'
                elif self.path=='/frame.jpg':
                    with owner.lock:
                        data=owner.frame
                        fresh=time.monotonic()-owner.stamp<1.5
                    if data is None or not fresh:
                        self.send_error(503,'No fresh frame')
                        return
                    kind='image/jpeg'
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type',kind)
                self.send_header('Content-Length',str(len(data)))
                self.send_header('Cache-Control','no-store')
                self.send_header('Cross-Origin-Resource-Policy','same-origin')
                self.send_header('X-Frame-Options','DENY')
                self.end_headers()
                self.wfile.write(data)
        self.server=HTTPServer(('127.0.0.1',port),Handler)
        self.thread=Thread(target=self.server.serve_forever,kwargs={'poll_interval':.1},daemon=True)
        self.thread.start()
        print(f'WEB_PREVIEW: http://{host}',flush=True)

    def publish(self,cv2,image):
        ok,encoded=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,80])
        if ok:
            with self.lock:
                self.frame=encoded.tobytes()
                self.stamp=time.monotonic()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    gui=p.add_mutually_exclusive_group()
    gui.add_argument('--preview',action='store_true',help='Show native camera GUI')
    gui.add_argument('--web-preview',action='store_true',help='Show read-only local browser GUI without Qt')
    p.add_argument('--web-port',type=int,default=8081)
    p.add_argument('--horizontal-fov-deg',type=float,default=60.)
    p.add_argument('--enable-output',action='store_true',help='Manual unloaded servo test only')
    p.add_argument('--motor',type=int,choices=PINS)
    p.add_argument('--direction',type=int,choices=(-1,1))
    p.add_argument('--motors',nargs='+',type=int,choices=PINS)
    p.add_argument('--directions',nargs='+',type=int,choices=(-1,1),help='One sign per motor, in --motors order')
    p.add_argument('--chip',type=int,default=0)
    p.add_argument('--gain',type=float,default=8.,help='Relative test sensitivity, microseconds per degree (2..8)')
    p.add_argument('--span-us',type=int,choices=BENCH_SPANS_US,default=50,
                   help='Unloaded test half-range around 1500 us; verify each motor individually before expanding')
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not 30 <= args.horizontal_fov_deg <= 110:
        p.error('FOV must be 30..110 degrees')
    if not 2 <= args.gain <= 8:
        p.error('Gain must be 2..8')
    if not 1024 <= args.web_port <= 65535:
        p.error('Invalid web port')
    if args.chip < 0:
        p.error('Invalid chip')
    try:
        selected=motor_selection(args.motor,args.direction,args.motors,args.directions,args.enable_output)
    except ValueError as exc:
        p.error(str(exc))
    import cv2
    import mediapipe as mp
    import numpy as np
    from .head_pose import observation_from_landmarks
    from .pose_camera import MODEL_PATH,_read_calibration
    from .pose_camera6 import CSICapture
    cal=_read_calibration(Path('calibration/csi-face.json'))
    if cal is None or not MODEL_PATH.is_file():
        raise RuntimeError('Missing CSI calibration or face model')
    vision=mp.tasks.vision
    options=vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,num_faces=2,
        min_face_detection_confidence=.65,min_face_presence_confidence=.65,
        min_tracking_confidence=.65,output_facial_transformation_matrixes=True)
    ref=None
    streak=0
    start=time.monotonic()
    report=-1.
    last_ms=-1
    previous_frame_time=None
    fps=0.
    if args.enable_output:
        print(f'PWM test range: {1500-args.span_us}..{1500+args.span_us} us; no calibrated joint limits',flush=True)
    if args.enable_output and input('Selected servos unloaded; all horns and links removed; each selected motor verified individually over the requested range if expanded; rated supply, wiring and cutoff verified; shafts clear? Type YES: ') != 'YES':
        print('Cancelled; no GPIO output',flush=True)
        return
    cap=CSICapture()
    h=None
    claimed=[]
    previous={m:1500 for m in selected}
    bursts={m:0 for m in selected}
    last_tx_result={m:None for m in selected}
    mode='BENCH' if args.enable_output else 'DRY_RUN'
    print(f'ZXZ {mode}: fixed camera; first five valid frames set reference',flush=True)
    web=None
    last_web=-1.
    try:
        if args.web_preview:
            web=WebPreview(args.web_port)
        if args.preview:
            cv2.namedWindow('A_iFace ZXZ',cv2.WINDOW_NORMAL)
            cv2.resizeWindow('A_iFace ZXZ',990,480)
        if args.enable_output:
            import lgpio
            h=lgpio.gpiochip_open(args.chip)
            for m in selected:
                pin=PINS[m]
                lgpio.gpio_claim_output(h,pin,0)
                claimed.append(pin)
            print(f'GPIO_READY chip={args.chip} motors={selected} BCM={claimed} gain={args.gain} us/deg span={args.span_us} us',flush=True)
        print('Starting face detector',flush=True)
        with vision.FaceLandmarker.create_from_options(options) as detector:
            print('Face detector ready',flush=True)
            while True:
                ok,frame=cap.read()
                if not ok:
                    raise RuntimeError('CSI frame unavailable')
                now=time.monotonic()
                if previous_frame_time is not None and now>previous_frame_time:
                    inst=1./(now-previous_frame_time)
                    fps=inst if fps==0 else .9*fps+.1*inst
                previous_frame_time=now
                last_ms=max(last_ms+1,int((now-start)*1000))
                height,width=frame.shape[:2]
                rgb=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),last_ms)
                faces=len(result.face_landmarks)
                status='HOLD_MULTIPLE_FACES' if faces>1 else 'HOLD_NO_FACE'
                target=None
                distance=None
                obs=None
                if faces==1:
                    status='HOLD_INVALID'
                    try:
                        obs=observation_from_landmarks(result.face_landmarks[0],result.facial_transformation_matrixes[0],width,height)
                        if abs(obs.pitch_deg)>25 or abs(obs.yaw_deg)>22 or abs(obs.roll_deg)>25:
                            status='HOLD_UNSUPPORTED_HEAD_POSE'
                        else:
                            distance=cal.estimate(obs.eye_spacing_px,obs.yaw_deg)
                            if distance<.51:
                                status='HOLD_TOO_CLOSE'
                            else:
                                raw=direction_targets(obs.cx,obs.cy,obs.yaw_deg,width,height,args.horizontal_fov_deg)
                                streak+=1
                                if streak>=5:
                                    if ref is None:
                                        ref=raw
                                    target=relative_targets(raw,ref)
                                    status='TRACK_ZXZ_DRY'
                                else:
                                    status='HOLD_REACQUIRING'
                    except (ValueError,IndexError,TypeError):
                        status='HOLD_INVALID'
                if status not in ('TRACK_ZXZ_DRY','HOLD_REACQUIRING'):
                    streak=0
                pulse={}
                if target is not None and h is not None:
                    status='TRACK_ZXZ_BENCH'
                    if not any(lgpio.tx_busy(h,pin,lgpio.TX_PWM) for pin in claimed):
                        for m,sign in selected.items():
                            us=bench_pulse(target[m-1],sign,previous[m],args.gain,args.span_us)
                            result_code=lgpio.tx_pulse(h,PINS[m],us,20000-us,0,10)
                            if result_code < 0:
                                raise RuntimeError(f'GPIO PWM rejected for motor {m}: {result_code}')
                            last_tx_result[m]=result_code
                            bursts[m]+=1
                            previous[m]=us
                            pulse[m]=us
                # Invalid/lost face: no new bursts; pending burst lasts nominally 200ms.
                if now-report>=1:
                    t=None if target is None else tuple(round(v,1) for v in target)
                    d=None if distance is None else round(distance*100,1)
                    out='MOTORS_OFF' if h is None else f'last_command_us={previous} new_burst_us={pulse} bursts={bursts} tx_result={last_tx_result}'
                    print(f'faces={faces} {status} distance_cm={d} motor_1Z_2X_3Z_deg={t} mode={mode} {out}',flush=True)
                    report=now
                if web is not None and now-last_web>=.09:
                    web.publish(cv2,preview_frame(cv2,np,frame,obs,status,faces,distance,target,selected,previous,mode,args.span_us,args.gain,fps))
                    last_web=now
                if args.preview:
                    cv2.imshow('A_iFace ZXZ',preview_frame(cv2,np,frame,obs,status,faces,distance,target,selected,previous,mode,args.span_us,args.gain,fps))
                    key=cv2.waitKey(1)&0xff
                    if key in (ord('q'),ord('Q'),27) or cv2.getWindowProperty('A_iFace ZXZ',cv2.WND_PROP_VISIBLE)<1:
                        break
    except KeyboardInterrupt:
        print('ZXZ stopped; switch external servo output OFF',flush=True)
    finally:
        try:
            if h is not None:
                try:
                    for pin in claimed:
                        try:
                            lgpio.gpio_free(h,pin)
                        except Exception as exc:
                            print(f'GPIO release warning for {pin}: {exc}; switch servo power OFF',flush=True)
                finally:
                    lgpio.gpiochip_close(h)
        finally:
            try:
                cap.release()
            finally:
                try:
                    if web is not None:
                        web.close()
                finally:
                    if args.preview:
                        cv2.destroyAllWindows()

if __name__=='__main__':
    main()
