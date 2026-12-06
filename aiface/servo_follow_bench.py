"""Manual, unloaded CSI + 3R relative servo response experiment.
Never attach links/phone or run at boot. Not calibrated physical IK control.
Default: compute and print only. Hardware requires explicit confirmation.
"""
import argparse
from math import degrees, radians, tan
from pathlib import Path
import time

from .core import MockMotion
from .head_pose import FixedCameraRig, SimulatedFollower, observation_from_landmarks
from .pose_camera import MODEL_PATH, _read_calibration
from .pose_camera6 import CSICapture

PINS = {1: 17, 2: 27, 3: 22}

def bench_pulses(angles, reference):
    """Relative demonstration scale, not a calibrated angle-to-PWM map."""
    return tuple(1500 + max(-50, min(50, round(2 * degrees(q-r))))
                 for q, r in zip(angles, reference))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motors', nargs='+', type=int, choices=PINS, default=[1])
    p.add_argument('--chip', type=int, default=0)
    p.add_argument('--enable-output', action='store_true')
    a = p.parse_args()
    if len(set(a.motors)) != len(a.motors) or a.chip < 0:
        p.error('Use unique motor numbers and a valid chip')
    import cv2
    import mediapipe as mp
    import numpy as np
    cal = _read_calibration(Path('calibration/csi-face.json'))
    if cal is None or not MODEL_PATH.is_file():
        raise RuntimeError('Missing CSI calibration or face model')
    if a.enable_output and input('All horns removed, rated external supply and cutoff verified, shafts clear? Type YES: ') != 'YES':
        return
    cap = CSICapture()
    h = None
    claimed = []
    try:
        if a.enable_output:
            import lgpio
            h = lgpio.gpiochip_open(a.chip)
            for m in a.motors:
                pin = PINS[m]
                lgpio.gpio_claim_output(h, pin, 0)
                claimed.append(pin)
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=2,
            min_face_detection_confidence=.65,
            min_face_presence_confidence=.65,
            min_tracking_confidence=.65,
            output_facial_transformation_matrixes=True)
        motion = MockMotion()
        ref = None
        streak = 0
        start = prev = time.monotonic()
        report = 0.
        last_ms = -1
        with vision.FaceLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('CSI frame unavailable')
                now = time.monotonic()
                dt = max(.001, min(.05, now-prev))
                prev = now
                height, width = frame.shape[:2]
                rig = FixedCameraRig(width, height, width/(2*tan(radians(30))), 0., .12)
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                last_ms = max(last_ms+1, int((now-start)*1000))
                detected = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)
                faces = len(detected.face_landmarks)
                status = 'HOLD_MULTIPLE_FACES' if faces > 1 else 'HOLD_NO_FACE'
                plan = None
                if faces == 1 and detected.facial_transformation_matrixes:
                    try:
                        obs = observation_from_landmarks(detected.face_landmarks[0], detected.facial_transformation_matrixes[0], width, height)
                        plan = SimulatedFollower(cal, rig).plan(obs, tuple(motion.q))
                        status = plan.status
                    except ValueError:
                        status = 'HOLD_INVALID'
                pulses = None
                if status == 'TRACK_SIMULATION':
                    streak += 1
                    if streak >= 5:
                        if ref is None:
                            ref = tuple(plan.joint_angles)
                            motion = MockMotion(initial=ref)
                        if motion.halted:
                            motion.reset()
                        q = motion.step(plan.joint_angles, dt)
                        pulses = bench_pulses(q, ref)
                        if h is not None and not any(lgpio.tx_busy(h, pin, lgpio.TX_PWM) for pin in claimed):
                            for m in a.motors:
                                us = pulses[m-1]
                                lgpio.tx_pulse(h, PINS[m], us, 20000-us, 0, 5)
                        status = 'TRACK_BENCH'
                    else:
                        status = 'HOLD_REACQUIRING'
                else:
                    streak = 0
                    motion.emergency_stop()
                    # Do not enqueue on invalid input. Existing finite burst ends within 100ms.
                if now-report >= 1.:
                    target = None if plan is None or plan.joint_angles is None else tuple(round(degrees(q),1) for q in plan.joint_angles)
                    print(f'faces={faces} {status} target_deg={target} pwm_us={pulses} mode={"BENCH" if h is not None else "DRY_RUN"}', flush=True)
                    report = now
    except KeyboardInterrupt:
        print('Stopped; turn external output OFF', flush=True)
    finally:
        try:
            if h is not None:
                try:
                    for pin in claimed:
                        try:
                            lgpio.gpio_free(h, pin)
                        except Exception:
                            pass
                finally:
                    lgpio.gpiochip_close(h)
        finally:
            cap.release()

if __name__ == '__main__':
    main()
