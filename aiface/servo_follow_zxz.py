"""ZXZ orientation-only face response bench; not physical position IK.
Motor order top to bottom: local Z, local X, base Z.
Fixed camera looking along +X, image right = -Y, image up = +Z.
Virtual tool +Z points along camera-to-face ray; top joint supplies local twist.
No link geometry, collision checking, or measured joint position.
No automatic boot or assembled-arm operation. Default is computation only.
"""
import argparse
from math import atan2, degrees, hypot, isfinite, radians, tan, sin, cos
from pathlib import Path
import time

PINS = {1: 17, 2: 27, 3: 22}


def wrap_deg(x):
    return (x + 180.) % 360. - 180.


def zxz_target(cx, cy, roll, width=640, height=480, hfov=60.):
    if not all(isfinite(x) for x in (cx, cy, roll, width, height, hfov)):
        raise ValueError('Nonfinite input')
    if not (0 < cx < 1 and 0 < cy < 1 and width > 0 and height > 0 and 30 <= hfov <= 110):
        raise ValueError('Invalid camera geometry')
    focal = width / (2 * tan(radians(hfov / 2)))
    x, y, z = 1., (.5-cx)*width/focal, (.5-cy)*height/focal
    # Rz(base) Rx(middle) Rz(top) applied to local +Z:
    # (sin(base)*sin(middle), -cos(base)*sin(middle), cos(middle)).
    base = degrees(atan2(x, -y))
    middle = degrees(atan2(hypot(x, y), z))
    return (roll, middle, base)  # top, middle, bottom


def relative_target(target, reference):
    return tuple(wrap_deg(q-r) for q, r in zip(target, reference))


def self_test():
    center = zxz_target(.5, .5, 0)
    assert center == (0., 90., 90.)
    assert zxz_target(.7, .5, 0)[2] < center[2]
    assert zxz_target(.5, .3, 0)[1] < center[1]
    assert zxz_target(.5, .5, 12)[0] == 12
    assert relative_target((179, 90, -179), (-179, 90, 179)) == (-2, 0, 2)
    for cx, cy in ((.2,.3),(.8,.7),(.5,.5)):
        _, middle, base = map(radians, zxz_target(cx, cy, 0))
        actual = (sin(base)*sin(middle), -cos(base)*sin(middle), cos(middle))
        f = 640/(2*tan(radians(30)))
        ray = (1., (.5-cx)*640/f, (.5-cy)*480/f)
        length = hypot(*ray)
        assert max(abs(a-b/length) for a,b in zip(actual,ray)) < 1e-9
    print('ZXZ orientation math: PASS')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--motors', nargs='+', type=int, choices=PINS, default=[1])
    p.add_argument('--chip', type=int, default=0)
    p.add_argument('--signs', nargs=3, type=int, choices=(-1,1),
                   help='Measured positive PWM vs positive joint directions, top middle bottom')
    p.add_argument('--enable-output', action='store_true')
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.chip < 0 or len(set(a.motors)) != len(a.motors):
        p.error('Invalid chip or repeated motor')
    if a.enable_output and a.signs is None:
        p.error('Hardware output requires measured --signs for all three motors')
    signs = a.signs or (1,1,1)
    import cv2
    import mediapipe as mp
    import numpy as np
    from .head_pose import observation_from_landmarks
    from .pose_camera import MODEL_PATH, _read_calibration
    from .pose_camera6 import CSICapture
    cal = _read_calibration(Path('calibration/csi-face.json'))
    if cal is None or not Path(MODEL_PATH).is_file():
        raise RuntimeError('Missing CSI distance calibration or face model')
    if a.enable_output and input('All horns and links removed, rated supply and physical cutoff checked, shafts clear? Type YES: ') != 'YES':
        return
    h = None
    claimed = []
    cap = CSICapture()
    try:
        if a.enable_output:
            import lgpio
            h = lgpio.gpiochip_open(a.chip)
            for m in a.motors:
                pin = PINS[m]
                lgpio.gpio_claim_output(h, pin, 0)
                claimed.append(pin)
        vision = mp.tasks.vision
        opts = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO, num_faces=2,
            min_face_detection_confidence=.65, min_face_presence_confidence=.65,
            min_tracking_confidence=.65, output_facial_transformation_matrixes=True)
        start = prev = time.monotonic()
        report = 0.
        last_ms = -1
        ref = None
        streak = 0
        q = [0.,0.,0.]
        print('Order: motor 1 Z top, motor 2 X middle, motor 3 Z bottom; orientation only; center face to set reference', flush=True)
        with vision.FaceLandmarker.create_from_options(opts) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('CSI frame unavailable')
                now = time.monotonic()
                dt = max(.001, min(.1, now-prev))
                prev = now
                height,width = frame.shape[:2]
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                last_ms = max(last_ms+1, int((now-start)*1000))
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),last_ms)
                faces = len(result.face_landmarks)
                status = 'HOLD_MULTIPLE_FACES' if faces>1 else 'HOLD_NO_FACE'
                target = distance = pulses = None
                if faces == 1 and result.facial_transformation_matrixes:
                    try:
                        obs = observation_from_landmarks(result.face_landmarks[0],result.facial_transformation_matrixes[0],width,height)
                        if abs(obs.pitch_deg)>25 or abs(obs.yaw_deg)>22 or abs(obs.roll_deg)>25:
                            status = 'HOLD_UNSUPPORTED_HEAD_POSE'
                        else:
                            distance = cal.estimate(obs.eye_spacing_px,obs.yaw_deg)
                            if distance < .45:
                                status = 'HOLD_DISTANCE'
                            else:
                                target = zxz_target(obs.cx,obs.cy,obs.roll_deg,width,height)
                                status = 'TRACK_ZXZ'
                    except ValueError:
                        status = 'HOLD_INVALID'
                if status == 'TRACK_ZXZ':
                    if ref is None and (abs(obs.cx-.5)>.15 or abs(obs.cy-.5)>.15):
                        streak = 0
                        status = 'HOLD_CENTER_REFERENCE'
                    else:
                        streak += 1
                        if streak < 5:
                            status = 'HOLD_REACQUIRING'
                        else:
                            if ref is None:
                                ref = target
                            delta = relative_target(target,ref)
                            for i in range(3):
                                goal = max(-25., min(25., delta[i]))
                                q[i] += max(-10*dt,min(10*dt,goal-q[i]))
                            # 2 us/degree is a bounded demo scale, NOT calibrated servo travel.
                            pulses = tuple(1500 + signs[i]*round(2*q[i]) for i in range(3))
                            if h is not None and not any(lgpio.tx_busy(h,pin,lgpio.TX_PWM) for pin in claimed):
                                for m in a.motors:
                                    us = pulses[m-1]
                                    lgpio.tx_pulse(h,PINS[m],us,20000-us,0,5)
                else:
                    streak = 0
                if now-report >= 1:
                    fmt = lambda v: None if v is None else tuple(round(x,1) for x in v)
                    print(f'faces={faces} {status} distance_cm={None if distance is None else round(distance*100,1)} virtual_deg={fmt(target)} relative_deg={fmt(q)} pwm_us={pulses} mode={"BENCH" if h is not None else "DRY_RUN"}',flush=True)
                    report = now
    except KeyboardInterrupt:
        print('Stopped; turn external output OFF',flush=True)
    finally:
        try:
            if h is not None:
                try:
                    for pin in claimed:
                        lgpio.gpio_free(h,pin)
                finally:
                    lgpio.gpiochip_close(h)
        finally:
            cap.release()


if __name__ == '__main__':
    main()
