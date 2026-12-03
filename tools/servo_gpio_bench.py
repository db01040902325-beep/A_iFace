"""Manual, unloaded, single-servo GPIO bench test. Never run at boot.
Not a robot-arm controller. No position feedback, physical stop or watchdog.
Use a suitable current-limited external supply and verified wiring.
"""
import argparse
import time

PINS = {1: 17, 2: 27, 3: 22}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chip', type=int, required=True, help='BCM GPIO chip index from gpiodetect')
    p.add_argument('--motor', type=int, choices=PINS, default=1)
    p.add_argument('--pulse-us', type=int, choices=(1450, 1500, 1550), default=1500)
    p.add_argument('--enable-output', action='store_true', help='Explicitly enable one short unloaded test')
    a = p.parse_args()
    if a.chip < 0:
        p.error('invalid chip index')
    pin = PINS[a.motor]
    print(f'GPIO chip {a.chip}; BCM {pin}; {a.pulse_us} us; 50 Hz; 50 cycles', flush=True)
    if not a.enable_output:
        print('DRY RUN: no GPIO output')
        return
    if input('Servo horn removed, supply and wiring verified, clear of shaft? Type YES: ') != 'YES':
        print('Cancelled; no GPIO output')
        return
    import lgpio
    h = lgpio.gpiochip_open(a.chip)
    claimed = False
    try:
        lgpio.gpio_claim_output(h, pin, 0)
        claimed = True
        lgpio.tx_pulse(h, pin, a.pulse_us, 20000 - a.pulse_us, 0, 50)
        deadline = time.monotonic() + 3.0
        while lgpio.tx_busy(h, pin, lgpio.TX_PWM):
            if time.monotonic() >= deadline:
                raise RuntimeError('Finite PWM did not finish in time; disconnect servo supply')
            time.sleep(0.01)
        lgpio.gpio_write(h, pin, 0)
        print('Finished finite pulse test; inspect physical movement')
    finally:
        try:
            if claimed:
                # Freeing a line cancels queued transmissions, including on interruption.
                # Do not use the zero-period PWM command rejected by Ubuntu lgpio.
                lgpio.gpio_free(h, pin)
        finally:
            lgpio.gpiochip_close(h)
    print('GPIO released; disconnect servo supply before rewiring')

if __name__ == '__main__':
    main()
