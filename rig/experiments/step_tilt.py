"""
Cautious incremental tilt mover. No position feedback exists, so this
never jumps to a target in one command -- it steps a few degrees at a
time with a pause between each, so a human watching can stop it (Ctrl-C,
or just cut power) before a bad step becomes a hard-limit collision.

Usage: python3 step_tilt.py <target_angle> [--step 3] [--pause 1.0]

Requires knowing the CURRENT commanded angle (there's no way to read the
servo's actual position) -- pass it with --from, or the script assumes
it's wherever the last command in this process's PCA9685 registers left
it, which is NOT reliable across script runs. Always pass --from with
the angle you know it's actually at (e.g. the level-position reference).
"""
import argparse
import time
from adafruit_servokit import ServoKit

TILT = 0  # 25kg servo, channel 0 as of 2026-07-30

kit = ServoKit(channels=16)


def step_to(current, target, step, pause):
    direction = 1 if target > current else -1
    angle = current
    print(f"starting at {angle:.1f}, target {target:.1f}, step {step:.1f}")
    while abs(target - angle) > 1e-6:
        next_step = min(step, abs(target - angle))
        angle += direction * next_step
        kit.servo[TILT].angle = angle
        print(f"  -> {angle:.1f}")
        time.sleep(pause)
    print(f"done, commanded angle now {angle:.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", type=float)
    p.add_argument("--from", dest="start", type=float, required=True,
                   help="angle you know it's actually at right now -- no position feedback exists, this is not verified")
    p.add_argument("--step", type=float, default=3.0)
    p.add_argument("--pause", type=float, default=1.0)
    args = p.parse_args()
    step_to(args.start, args.target, args.step, args.pause)
