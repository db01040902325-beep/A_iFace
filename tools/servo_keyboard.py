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
SPANS = (50, 100, 150, 200)

def next_pulse(previous, key, span):
    if span not in SPANS or not 1500-span <= previous <= 1500+span:
        raise ValueError("Invalid pulse range")
    if key not in ("a", "d", "c"):
        raise ValueError("Invalid motion key")
    goal = previous + {"a": -10, "d": 10, "c": 0}[key]
    if key == "c":
        goal = previous + max(-10, min(10, 1500-previous))
    return max(1500-span, min(1500+span, goal))

def self_test():
    for span in SPANS:
        assert next_pulse(1500,"a",span) == 1490
        assert next_pulse(1500,"d",span) == 1510
        assert next_pulse(1500-span,"a",span) == 1500-span
        assert next_pulse(1500+span,"d",span) == 1500+span
        assert next_pulse(1500+span,"c",span) == 1500+span-10
        assert next_pulse(1500-span,"c",span) == 1500-span+10
        assert next_pulse(1500,"c",span) == 1500
    print("Keyboard self-test PASS (28 checks; no GPIO)")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chip",type=int,default=0)
    p.add_argument("--span-us",type=int,choices=SPANS,default=50)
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
    print(f"Range {1500-a.span_us}..{1500+a.span_us} us. One servo at a time.")
    print("1/2/3: select | a: -10 us | d: +10 us | c: 10 us toward center | q: quit")
    print("Software target starts at 1500 us, not measured shaft position.")
    if a.enable_output and input("All horns/links removed, supply and cutoff verified, shafts clear? Type YES: ") != "YES":
        return
    h = None
    claimed = []
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    selected = 1
    targets = dict.fromkeys(PINS,1500)
    try:
        if a.enable_output:
            import lgpio
            h = lgpio.gpiochip_open(a.chip)
            for pin in PINS.values():
                lgpio.gpio_claim_output(h,pin,0)
                claimed.append(pin)
        print("BENCH" if h is not None else "DRY_RUN (no GPIO)",flush=True)
        tty.setcbreak(fd)
        while True:
            key = sys.stdin.read(1).lower()
            if key in ("q","\x04",""):
                break
            if key in ("1","2","3"):
                selected = int(key)
                print(f"Selected motor {selected}; BCM{PINS[selected]}; target={targets[selected]} us",flush=True)
                continue
            if key not in ("a","d","c"):
                continue
            us = next_pulse(targets[selected],key,a.span_us)
            if h is not None:
                pin = PINS[selected]
                result = lgpio.tx_pulse(h,pin,us,20000-us,0,25)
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
