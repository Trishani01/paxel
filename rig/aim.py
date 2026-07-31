from adafruit_servokit import ServoKit
import time

kit = ServoKit(channels=16)
PAN, TILT = 1, 0   # inverted 2026-07-30: 25kg tilt servo is on channel 0, pan on channel 1

PAN_MIN, PAN_MAX = 5, 175
TILT_MIN, TILT_MAX = 15, 80   # TILT_MAX=80 is a HARD physical limit on the new
                               # 25kg mount, measured 2026-07-31: above 80 the
                               # nozzle hits the ground. TILT_MIN=15 is the OLD
                               # servo's limit, UNVERIFIED on this hardware --
                               # test cautiously in small steps.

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
