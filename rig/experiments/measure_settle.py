"""
Measures real MG996R settle time for worst-case pan and tilt moves under
the current mounted load, to calibrate SERVO_SETTLE_S in fire_control.py.
Report only -- this script does not write its result anywhere; update the
constant by hand after reviewing the numbers below.

Method: command a full-range move on one axis (the other held at center),
capture grayscale frames at ~100ms intervals for a 5s window starting at
the moment the move is commanded, and find the first frame after which
frame-to-frame difference stays at noise floor for the rest of the
window. That's this run's settle time. Repeat 5x per axis, take the
slowest per axis, then the slowest across both axes, apply 1.5x margin.

Tilt is measured separately from pan (not just assumed to inherit pan's
number) because it's gravity-loaded differently -- a vertical move can
plausibly settle slower or faster than a horizontal one of similar size
even though tilt's own range (160 deg) is close to pan's (170 deg).

Note: capture_array() includes real sensor/ISP pipeline latency, which
biases the measured settle time slightly LONG relative to the servo's
actual physical stop -- i.e. the bias runs in the safe direction for a
constant that gates firing.
"""
import time
import numpy as np
from picamera2 import Picamera2
from adafruit_servokit import ServoKit

PAN, TILT = 1, 0   # inverted 2026-07-30: 25kg tilt servo is on channel 0, pan on channel 1
PAN_CENTER, TILT_CENTER = 90, 145   # TILT_CENTER=145: practical search default
                                     # (125 is the spirit-level "level" reference,
                                     # but frames close-range targets poorly).
                                     # INCREASING tilt = up/level, DECREASING =
                                     # toward ground (90=straight down, 45=hit
                                     # the mounting plate, both unsafe).
TILT_TEST_MIN, TILT_TEST_MAX = 115, 160   # HARD LIMIT confirmed 2026-07-31: never pass under 115

AXES = {
    "PAN":  {"channel": PAN,  "start": 5,  "end": 175, "hold_channel": TILT, "hold_angle": TILT_CENTER},
    "TILT": {"channel": TILT, "start": TILT_TEST_MIN, "end": TILT_TEST_MAX, "hold_channel": PAN,  "hold_angle": PAN_CENTER},
}

CAPTURE_INTERVAL_S = 0.1
CAPTURE_WINDOW_S = 5.0
NOISE_FLOOR = 2.0     # mean abs grayscale diff (0-255) below this = "no motion"
RUNS = 5
MARGIN = 1.5

kit = ServoKit(channels=16)


def to_gray(frame):
    return frame.mean(axis=2) if frame.ndim == 3 else frame.astype(float)


def measure_once(picam2, axis_name, axis, run_idx):
    kit.servo[axis["hold_channel"]].angle = axis["hold_angle"]
    kit.servo[axis["channel"]].angle = axis["start"]
    time.sleep(1.5)  # let it fully arrive before the timed move starts

    frames, timestamps = [], []
    t0 = time.monotonic()
    kit.servo[axis["channel"]].angle = axis["end"]  # worst-case move, timing starts now
    next_tick = t0

    while True:
        now = time.monotonic()
        if now - t0 >= CAPTURE_WINDOW_S:
            break
        frames.append(to_gray(picam2.capture_array()))
        timestamps.append(now - t0)
        next_tick += CAPTURE_INTERVAL_S
        sleep_for = next_tick - time.monotonic()
        if sleep_for > 0:
            time.sleep(sleep_for)

    diffs = [None] + [
        float(np.abs(frames[i] - frames[i - 1]).mean())
        for i in range(1, len(frames))
    ]

    settle_idx = None
    for i in range(1, len(diffs)):
        if all(d < NOISE_FLOOR for d in diffs[i:]):
            settle_idx = i
            break

    actual_intervals = [timestamps[i] - timestamps[i - 1] for i in range(1, len(timestamps))]
    mean_interval = sum(actual_intervals) / len(actual_intervals) if actual_intervals else 0

    print(f"  {axis_name} run {run_idx}: {len(frames)} frames, mean capture interval "
          f"{mean_interval*1000:.0f}ms (target {CAPTURE_INTERVAL_S*1000:.0f}ms)")
    print(f"  diffs: " + " ".join(f"{d:.1f}" if d is not None else "  -" for d in diffs))

    if settle_idx is None:
        raise RuntimeError(
            f"{axis_name} run {run_idx}: motion never reached noise floor within "
            f"{CAPTURE_WINDOW_S}s window -- extend CAPTURE_WINDOW_S and rerun"
        )

    settle_time = timestamps[settle_idx]
    print(f"  {axis_name} run {run_idx}: settled at t={settle_time:.3f}s (frame {settle_idx}/{len(frames)})")
    return settle_time


def main():
    kit.servo[PAN].angle = PAN_CENTER
    kit.servo[TILT].angle = TILT_CENTER
    time.sleep(1)

    picam2 = Picamera2()
    config = picam2.create_video_configuration(main={"size": (640, 480), "format": "RGB888"})
    picam2.configure(config)
    picam2.start()
    time.sleep(1)  # let AE/AWB converge before locking them

    # Lock exposure/gain/white-balance to their converged values. Without
    # this, AE/AWB can still be adjusting during a run and a brightness or
    # colour shift between frames reads as "motion" in the pixel-diff even
    # with zero physical movement -- a false positive that looks exactly
    # like an unsettled servo.
    meta = picam2.capture_metadata()
    picam2.set_controls({
        "AeEnable": False,
        "AwbEnable": False,
        "ExposureTime": meta["ExposureTime"],
        "AnalogueGain": meta["AnalogueGain"],
        "ColourGains": meta["ColourGains"],
    })
    time.sleep(0.5)  # let the lock apply

    all_results = {}
    try:
        for axis_name, axis in AXES.items():
            print(f"=== {axis_name}: {axis['start']} -> {axis['end']} ===")
            results = []
            for run in range(1, RUNS + 1):
                print(f"--- {axis_name} run {run}/{RUNS} ---")
                results.append(measure_once(picam2, axis_name, axis, run))
            all_results[axis_name] = results
    finally:
        picam2.stop()

    print()
    overall_slowest = 0.0
    for axis_name, results in all_results.items():
        slowest = max(results)
        overall_slowest = max(overall_slowest, slowest)
        print(f"{axis_name} runs: {[f'{r:.3f}' for r in results]}")
        print(f"{axis_name} slowest: {slowest:.3f}s")

    recommended = overall_slowest * MARGIN
    print()
    print(f"overall slowest (either axis): {overall_slowest:.3f}s")
    print(f"recommended SERVO_SETTLE_S ({MARGIN}x margin): {recommended:.3f}s")
    print("NOT written to fire_control.py -- update SERVO_SETTLE_S by hand after reviewing this.")


if __name__ == "__main__":
    main()
