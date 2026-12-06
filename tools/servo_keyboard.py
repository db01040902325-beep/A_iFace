"""Keyboard bench test for A_iFace: one unloaded servo moves per keypress.
No automatic face tracking, no position feedback, no load holding.
Never use on an assembled arm or at boot.
"""
import argparse
import sys
import termios
import time
import tty

PINS = {1: 17, 2: 27, 3: 22}
SPANS = tuple(range(50, 901, 50))

def calibrated_bounds(low, high):
    # Inset 5% on each side of the individually measured usable interval.
    if not 500 <= low < 1500 < high <= 2500:
        raise ValueError('Measured endpoints must bracket 1500 within 500..2500 us')
    margin = (high-low+19)//20
    lo,hi = low+margin,high-margin
    if not lo <= 1500 <= hi:
        raise ValueError('Trimmed range does not include the reference pulse')
    return lo,hi


def next_pulse(previous, key, span, bounds=None, step=100):
    if span not in SPANS:
        raise ValueError('Invalid span')
    low,high = bounds if bounds is not None else (1500-span,1500+span)
    if step not in (10, 100) or not 600 <= low <= 1500 <= high <= 2400 or not low <= previous <= high:
        raise ValueError('Invalid pulse range')
    if key not in ("a", "d", "c"):
        raise ValueError("Invalid motion key")
    goal = 1500 if key == "c" else previous + {"a": -step, "d": step}[key]
    return max(low, min(high, goal))

def self_test():
    for span in SPANS:
        assert next_pulse(1500,"a",span) == 1500-min(100,span)
        assert next_pulse(1500,"d",span) == 1500+min(100,span)
        assert next_pulse(1500-span,"a",span) == 1500-span
        assert next_pulse(1500+span,"d",span) == 1500+span
        assert next_pulse(1500+span,"c",span) == 1500
        assert next_pulse(1500-span,"c",span) == 1500
        assert next_pulse(1500,"c",span) == 1500
    assert calibrated_bounds(1000,2000) == (1050,1950)
    assert calibrated_bounds(1100,1900) == (1140,1860)
    assert next_pulse(1860,"d",450,(1140,1860)) == 1860
    assert next_pulse(1140,"a",450,(1140,1860)) == 1140
    assert next_pulse(1930,"d",450) == 1950
    assert next_pulse(1070,"a",450) == 1050
    assert next_pulse(1860,"c",450,(1140,1860)) == 1500
    assert next_pulse(1140,"c",450,(1140,1860)) == 1500
    assert calibrated_bounds(500,2500) == (600,2400)
    assert next_pulse(2300,"d",900) == 2400
    assert next_pulse(700,"a",900) == 600
    assert next_pulse(2400,"c",900) == 1500
    assert next_pulse(1500,"d",900,step=10) == 1510
    print("Keyboard self-test PASS (139 checks; no GPIO)")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chip",type=int,default=0)
    p.add_argument("--span-us",type=int,choices=SPANS,default=50)
    p.add_argument("--calibrated-us",nargs=6,type=int,metavar="US",
                   help="Measured low/high pairs for motors 1,2,3; trim each by 5 percent per end")
    p.add_argument("--probe",type=int,choices=PINS,help="Single unloaded motor range assessment; 10 us steps")
    p.add_argument("--enable-output",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.chip < 0:
        p.error("Invalid GPIO chip")
    if not sys.stdin.isatty():
        p.error("Run in an interactive terminal")
    if a.probe is not None and a.calibrated_us is not None:
        p.error("Use probe or calibrated endpoints, not both")
    if a.enable_output and a.span_us > 450 and a.calibrated_us is None and a.probe is None:
        p.error("Wide output requires individually verified --calibrated-us endpoints or single motor --probe")
    limits = dict.fromkeys(PINS,(1500-a.span_us,1500+a.span_us))
    if a.calibrated_us is not None:
        try:
            limits = {m:calibrated_bounds(*a.calibrated_us[2*(m-1):2*m]) for m in PINS}
            if any(not 600 <= lo <= 1500 <= hi <= 2400 for lo,hi in limits.values()):
                raise ValueError("Trimmed range exceeds the bench limits")
        except ValueError as exc:
            p.error(str(exc))
    print(f"PWM ranges by motor: {limits}. One servo at a time.")
    step = 10 if a.probe is not None else 100
    print(f"1/2/3: select | a: -{step} us | d: +{step} us | c: center (1500 us) | q: quit")
    if a.probe is not None:
        print(f"Probe motor {a.probe} only; stop at first sign of binding, buzzing or no further movement; do not seek hard stops.")
    print("Software target starts at 1500 us, not measured shaft position.")
    if a.enable_output and input("All horns/links removed; supply and cutoff verified; shafts clear; expanded ranges individually assessed; stop on buzz/stall? Type YES: ") != "YES":
        return
    h = None
    claimed = []
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    selected = a.probe or 1
    targets = dict.fromkeys(PINS,1500)
    try:
        if a.enable_output:
            import lgpio
            h = lgpio.gpiochip_open(a.chip)
            for pin in ([PINS[a.probe]] if a.probe is not None else PINS.values()):
                lgpio.gpio_claim_output(h,pin,0)
                claimed.append(pin)
        print("BENCH" if h is not None else "DRY_RUN (no GPIO)",flush=True)
        tty.setcbreak(fd)
        while True:
            key = sys.stdin.read(1).lower()
            if key in ("q","\x04",""):
                break
            if key in ("1","2","3"):
                if a.probe is not None and int(key) != a.probe:
                    continue
                selected = int(key)
                print(f"Selected motor {selected}; BCM{PINS[selected]}; target={targets[selected]} us",flush=True)
                continue
            if key not in ("a","d","c"):
                continue
            us = next_pulse(targets[selected],key,a.span_us,limits[selected],step)
            if h is not None:
                pin = PINS[selected]
                result = lgpio.tx_pulse(h,pin,us,20000-us,0,50 if key == "c" else 25)
                if result < 0:
                    raise RuntimeError(f"PWM rejected: {result}")
                deadline = time.monotonic()+3
                while lgpio.tx_busy(h,pin,lgpio.TX_PWM):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("PWM timeout; switch servo power OFF")
                    time.sleep(.01)
                lgpio.gpio_write(h,pin,0)
            targets[selected] = us
            print(f"Motor {selected} | target={us} us | {targets}",flush=True)
            # Drop keys accumulated while the finite burst was running.
            termios.tcflush(fd,termios.TCIFLUSH)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            termios.tcsetattr(fd,termios.TCSADRAIN,old)
        finally:
            if h is not None:
                try:
                    for pin in claimed:
                        try:
                            lgpio.gpio_free(h,pin)
                        except Exception as exc:
                            print(f"GPIO release warning: {exc}")
                finally:
                    lgpio.gpiochip_close(h)
        print("Stopped. Switch external servo power OFF; no holding torque guaranteed.",flush=True)

if __name__ == "__main__":
    main()
