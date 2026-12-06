"""ZXZ three-axis face-direction preview. No GPIO or actuator commands.

Motor numbers are physical, top to bottom: 1=local Z, 2=local X, 3=base Z.
This is a relative directional experiment, not calibrated position IK.
Assume base +Z up, +Y toward face, +X image right, fixed level camera.
"""
import argparse
from math import atan2, cos, degrees, hypot, isfinite, radians, sin, tan
from pathlib import Path
import time

PINS = {1: 17, 2: 27, 3: 22}
LIMIT_DEG = 25.0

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
    print('ZXZ self-test PASS (9 checks; no GPIO)',flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--horizontal-fov-deg',type=float,default=60.)
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not 30 <= args.horizontal_fov_deg <= 110:
        p.error('FOV must be 30..110 degrees')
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
    cap=CSICapture()
    print('ZXZ DRY RUN: face camera fixed; motors OFF; first five valid frames set reference',flush=True)
    try:
        with vision.FaceLandmarker.create_from_options(options) as detector:
            while True:
                ok,frame=cap.read()
                if not ok:
                    raise RuntimeError('CSI frame unavailable')
                now=time.monotonic()
                last_ms=max(last_ms+1,int((now-start)*1000))
                height,width=frame.shape[:2]
                rgb=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),last_ms)
                faces=len(result.face_landmarks)
                status='HOLD_MULTIPLE_FACES' if faces>1 else 'HOLD_NO_FACE'
                target=None
                distance=None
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
                if now-report>=1:
                    t=None if target is None else tuple(round(v,1) for v in target)
                    d=None if distance is None else round(distance*100,1)
                    print(f'faces={faces} {status} distance_cm={d} motor_1Z_2X_3Z_deg={t} MOTORS_OFF',flush=True)
                    report=now
    except KeyboardInterrupt:
        print('ZXZ dry run stopped',flush=True)
    finally:
        cap.release()

if __name__=='__main__':
    main()
