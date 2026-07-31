from adafruit_servokit import ServoKit
import time

kit = ServoKit(channels=16)
PAN, TILT = 1, 0   # inverted 2026-07-30: 25kg tilt servo is on channel 0, pan on channel 1

PAN_MIN, PAN_MAX = 5, 175
TILT_MIN, TILT_MAX = 100, 125   # Conservative, only using tested-safe points:
                                  # 100 confirmed fine, 125 = level. 90 and below
                                  # are known unsafe (90=straight down, 45=hit
                                  # the mounting plate). Range above 125 UNTESTED.

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def point_at(pan_angle, tilt_angle):
    pan_angle = clamp(pan_angle, PAN_MIN, PAN_MAX)
    tilt_angle = clamp(tilt_angle, TILT_MIN, TILT_MAX)
    kit.servo[PAN].angle = pan_angle
    kit.servo[TILT].angle = tilt_angle
    print(f"pan={pan_angle}, tilt={tilt_angle}")

point_at(90, 90)
time.sleep(1)
point_at(45, 90)
time.sleep(1)
point_at(135, 90)
time.sleep(1)
point_at(90, 45)
time.sleep(1)
point_at(90, 135)
time.sleep(1)
point_at(90, 90)
print("stage 1 done")
