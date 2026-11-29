"""
Closed-loop beam-spot alignment, then fire.

Rationale (2026-08-10): open-loop camera->nozzle correction has been the
single biggest source of misses. At this rig's ~1cm standoff the parallax
correction is atan(offset/range), which is hypersensitive near contact --
a 1mm error in a hand-measured offset swings aim by several degrees, and
every remount invalidates the constants. The focal point is sub-1cm and
can't be moved without new optics, so we're stuck in that regime.

So this script sidesteps the geometry entirely. The camera can see the
beam spot (450nm is plainly visible in frame), so instead of PREDICTING
where the nozzle points, we OBSERVE it:

  1. capture a baseline frame (laser off) -> YOLO gives the target's pixel
     position AND a real confidence for the fire gate
  2. fire a short spotting pulse, capturing a frame while it's lit
  3. difference the two frames -> the beam spot's pixel position
  4. pixel error between spot and target -> servo correction -> repeat

Both target and spot are measured in the SAME image, so when their pixels
coincide the beam is physically on the target. No offset constants, no
standoff assumption, no parallax model -- and it self-corrects for mount
drift, servo slop and remounts.

The loop also measures its own deg/pixel gain as it goes (from how far the
spot actually moved in response to a commanded move), so it needs no
pre-calibration and adapts if the geometry changes.

SAFETY
A "spotting pulse" is a FULL-POWER emission. This driver is on/off over
GPIO with no power control implemented, so there is no harmless low-power
pilot beam -- each pulse will mark whatever it lands on, and on the first
iteration that may be off-target. Mitigations: pulses are short
(SPOT_PULSE_S), the iteration count is capped (MAX_ITERS), every pulse
goes through FireController carrying a real YOLO confidence (not a manual
override), and the whole sequence requires explicit operator approval
before the first pulse. If the spot can't be seen, or the target jumps,
the run aborts rather than firing blind.
"""
import argparse
import logging
import math
import os
import threading
import time

import cv2
import numpy as np

import sys
from pathlib import Path

_RIG_DIR = Path(__file__).resolve().parent.parent
if str(_RIG_DIR) not in sys.path:
    sys.path.insert(0, str(_RIG_DIR))

from detect_and_aim import (
    find_targets, aim, nozzle_fire_angle, clamp, model,
    PAN_CENTER, TILT_CENTER, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX,
    HFOV, VFOV, MODEL_CONF, LOW_BIAS, EDGE_MARGIN_PX, SERVO_SETTLE_S,
)
from fire_control import FireController, MAX_DWELL_S

log = logging.getLogger("spot_align_fire")

FIRE_SIGNAL = "/tmp/fire_now"
ABORT_SIGNAL = "/tmp/fire_abort"
WAIT_TIMEOUT_S = 180.0

# Spotting pulse: long enough to comfortably contain the in-flight capture,
# short enough to limit collateral marking when the first iteration is off.
SPOT_PULSE_S = 1.0
CAPTURE_DELAY_S = 0.25   # into the pulse before grabbing the lit frame

# Alignment loop.
MAX_ITERS = 4
HIT_TOLERANCE_PX = 18.0   # spot within this many px of target = aligned
DAMPING = 0.6             # <1 to avoid overshoot/oscillation
MAX_STEP_DEG = 6.0        # never command a huge jump off one noisy reading

# Spot detection. The laser saturates the sensor, so the frame difference at
# the spot is large; anything below this is "no spot seen" rather than a
# faint one, and we abort instead of guessing.
SPOT_MIN_DIFF = 60.0      # 0-255 blue-channel increase at the spot's peak
SPOT_CORE_FRAC = 0.85     # keep only pixels near the peak -- the saturated
                          # core, not the wide diffuse glow around it

# If the detected target jumps further than this between iterations we've
# almost certainly latched onto a different plant -- abort, don't chase it.
TARGET_JUMP_LIMIT_PX = 250.0

# Initial deg/pixel guess before the loop has measured its own gain. Based
# on camera FOV; the true gain differs (moving the assembly moves camera and
# beam together, so spot-vs-target error does not track camera FOV exactly),
# which is precisely why it gets measured and replaced after the first move.
INITIAL_PAN_GAIN = HFOV / 1280.0
INITIAL_TILT_GAIN = VFOV / 720.0
GAIN_MIN_FRAC, GAIN_MAX_FRAC = 0.1, 10.0   # sanity clamp on measured gain


def _open_camera(exposure_us=None):
    """picamera2 with AE/AWB LOCKED. The lock matters: baseline and lit
    frames must share exposure or the difference is dominated by the
    camera's own reaction to the bright spot rather than the spot itself
    (same failure mode that contaminated measure_settle.py early on).

    exposure_us forces a specific (short) exposure instead of the scene's
    own converged one. In daylight an auto-converged exposure renders the
    scene correctly and the laser spot adds almost nothing on top of
    already-bright sunlit soil; deliberately under-exposing crushes the
    scene toward black while the spot -- which is orders of magnitude
    brighter -- still saturates. Standard trick for laser spot detection
    outdoors."""
    from picamera2 import Picamera2
    picam2 = Picamera2()
    picam2.configure(picam2.create_video_configuration(
        main={"size": (1280, 720), "format": "RGB888"}))
    picam2.start()
    time.sleep(1.0)  # let AE/AWB converge before freezing them
    meta = picam2.capture_metadata()
    controls = {
        "AeEnable": False,
        "AwbEnable": False,
        "ExposureTime": meta["ExposureTime"] if exposure_us is None else int(exposure_us),
        "AnalogueGain": meta["AnalogueGain"] if exposure_us is None else 1.0,
        "ColourGains": meta["ColourGains"],
    }
    picam2.set_controls(controls)
    time.sleep(0.5)
    return picam2


def detect_target_px(img):
    """YOLO on an in-memory frame. Returns (conf, x, y) in PIXELS -- not
    angles -- because the alignment loop compares it directly against the
    observed beam spot in the same frame. Same edge-clipping filter and
    LOW_BIAS crown aim-point convention as detect_and_aim.best_detection()."""
    h, w = img.shape[:2]
    results = model(img, imgsz=640, conf=MODEL_CONF, verbose=False)
    boxes = results[0].boxes
    if len(boxes) == 0:
        return None

    candidates = []
    for b in boxes:
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
        if (x1 > EDGE_MARGIN_PX and y1 > EDGE_MARGIN_PX
                and x2 < w - EDGE_MARGIN_PX and y2 < h - EDGE_MARGIN_PX):
            candidates.append((float(b.conf[0]), x1, y1, x2, y2))
    if not candidates:
        return None

    conf, x1, y1, x2, y2 = max(candidates, key=lambda c: c[0])
    return conf, (x1 + x2) / 2, y1 + LOW_BIAS * (y2 - y1)


def detect_spot_px(baseline, lit):
    """Locate the beam spot by differencing an unlit and a lit frame.
    Differencing (rather than absolute brightness thresholding) is what
    makes this robust to scene brightness, sunlight, and soil/foliage
    albedo -- only what CHANGED between the two frames survives.

    Works on the BLUE channel, signed, NOT grayscale. Measured live
    2026-08-11 in daylight: the same pulse gave a grayscale peak of 25
    (indistinguishable from noise) but a blue-channel peak of 255, fully
    saturated. 450nm lands almost entirely in blue, so converting to
    grayscale averages the signal down by ~3x against unchanged red and
    green -- enough to lose it entirely.

    Also isolates the saturated CORE rather than taking a centroid over
    everything above a threshold: a 10W beam floods the surrounding area
    with diffuse blue scatter (that same frame had 100k pixels above a
    modest threshold), so a naive centroid reports the middle of the glow
    instead of the spot. Thresholding near the peak and keeping the largest
    connected blob picks out the actual impact point."""
    a = baseline[:, :, 0].astype(np.int16)
    b = lit[:, :, 0].astype(np.int16)
    diff = np.clip(b - a, 0, 255).astype(np.uint8)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)

    peak = float(diff.max())
    if peak < SPOT_MIN_DIFF:
        log.info("spot not seen (peak blue-channel diff %.1f < %.1f)", peak, SPOT_MIN_DIFF)
        return None

    mask = (diff >= peak * SPOT_CORE_FRAC).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None

    # label 0 is background; take the largest real component
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[idx, cv2.CC_STAT_AREA])
    cx, cy = centroids[idx]
    log.info("spot core: %d px at (%.0f, %.0f), blue peak %.0f", area, cx, cy, peak)
    return float(cx), float(cy)


def pulse_and_capture(controller, picam2, conf):
    """Fire one short spotting pulse, grabbing a frame while it is lit.

    The capture runs on a side thread because FireController.trigger()
    blocks for the whole dwell -- we need the shutter to open DURING the
    emission, not after it. conf is a real YOLO confidence from the
    baseline frame, so the fire gate stays meaningful for spotting pulses
    too (no manual override)."""
    grabbed = {}

    def _grab():
        time.sleep(CAPTURE_DELAY_S)
        grabbed["frame"] = picam2.capture_array()

    t = threading.Thread(target=_grab)
    t.start()
    try:
        controller.arm()
        controller.begin_aim()
        fired = controller.trigger(conf, dwell_s=SPOT_PULSE_S)
    finally:
        t.join()

    if not fired:
        return None
    return grabbed.get("frame")


def align_loop(controller, picam2, pan, tilt):
    """Iteratively drive the beam spot onto the target. Returns the aligned
    (pan, tilt) or None if it could not converge safely."""
    pan_gain, tilt_gain = INITIAL_PAN_GAIN, INITIAL_TILT_GAIN
    prev = None   # (err_x, err_y, step_pan, step_tilt) from the last iteration
    last_target = None

    for i in range(1, MAX_ITERS + 1):
        baseline = picam2.capture_array()
        target = detect_target_px(baseline)
        if target is None:
            log.info("iter %d: target not detected in baseline frame, aborting", i)
            return None
        conf, tx, ty = target

        if last_target is not None:
            jump = math.hypot(tx - last_target[0], ty - last_target[1])
            if jump > TARGET_JUMP_LIMIT_PX:
                log.info("iter %d: target jumped %.0fpx (>%.0f) -- likely a different "
                         "plant, aborting rather than chasing it", i, jump, TARGET_JUMP_LIMIT_PX)
                return None
        last_target = (tx, ty)

        lit = pulse_and_capture(controller, picam2, conf)
        if lit is None:
            log.info("iter %d: spotting pulse did not fire (gate failed), aborting", i)
            return None

        spot = detect_spot_px(baseline, lit)
        if spot is None:
            log.info("iter %d: beam spot not visible -- aborting instead of firing blind", i)
            return None
        sx, sy = spot

        err_x, err_y = tx - sx, ty - sy
        err = math.hypot(err_x, err_y)
        log.info("iter %d: target=(%.0f,%.0f) spot=(%.0f,%.0f) err=(%.0f,%.0f) |%.0f|px conf=%.2f",
                 i, tx, ty, sx, sy, err_x, err_y, err, conf)

        if err <= HIT_TOLERANCE_PX:
            log.info("ALIGNED after %d iteration(s): spot within %.0fpx of target", i, err)
            return pan, tilt

        # Measure the real gain from what the last commanded move actually
        # did to the error -- free calibration, no extra pulses, and it
        # adapts if the rig geometry changes.
        if prev is not None:
            pe_x, pe_y, ps_pan, ps_tilt = prev
            moved_x, moved_y = pe_x - err_x, pe_y - err_y
            if abs(moved_x) > 1.0 and abs(ps_pan) > 1e-6:
                measured = abs(ps_pan / moved_x)
                lo, hi = INITIAL_PAN_GAIN * GAIN_MIN_FRAC, INITIAL_PAN_GAIN * GAIN_MAX_FRAC
                pan_gain = clamp(measured, lo, hi)
            if abs(moved_y) > 1.0 and abs(ps_tilt) > 1e-6:
                measured = abs(ps_tilt / moved_y)
                lo, hi = INITIAL_TILT_GAIN * GAIN_MIN_FRAC, INITIAL_TILT_GAIN * GAIN_MAX_FRAC
                tilt_gain = clamp(measured, lo, hi)
            log.info("       measured gain: pan %.4f deg/px, tilt %.4f deg/px",
                     pan_gain, tilt_gain)

        step_pan = clamp(-err_x * pan_gain * DAMPING, -MAX_STEP_DEG, MAX_STEP_DEG)
        step_tilt = clamp(err_y * tilt_gain * DAMPING, -MAX_STEP_DEG, MAX_STEP_DEG)

        pan = clamp(pan + step_pan, PAN_MIN, PAN_MAX)
        tilt = clamp(tilt + step_tilt, TILT_MIN, TILT_MAX)
        log.info("       correcting by pan %+.2f tilt %+.2f -> pan=%.1f tilt=%.1f",
                 step_pan, step_tilt, pan, tilt)
        aim(pan, tilt)
        time.sleep(SERVO_SETTLE_S)

        prev = (err_x, err_y, step_pan, step_tilt)

    log.info("did not converge within %d iterations, aborting", MAX_ITERS)
    return None


def wait_for_approval():
    """Operator gate. Nothing -- including the first spotting pulse -- fires
    before this returns True."""
    for f in (FIRE_SIGNAL, ABORT_SIGNAL):
        if os.path.exists(f):
            os.remove(f)
    waited = 0.0
    while waited < WAIT_TIMEOUT_S:
        if os.path.exists(ABORT_SIGNAL):
            os.remove(ABORT_SIGNAL)
            return False
        if os.path.exists(FIRE_SIGNAL):
            os.remove(FIRE_SIGNAL)
            return True
        time.sleep(0.2)
        waited += 0.2
    return False


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--dwell", type=float, default=MAX_DWELL_S)
    p.add_argument("--start-pan", type=float, default=PAN_CENTER)
    p.add_argument("--start-tilt", type=float, default=TILT_CENTER)
    p.add_argument("--no-scan", action="store_true",
                   help="Skip the pan sweep; just look at start-pan/start-tilt.")
    p.add_argument("--dry-run", action="store_true",
                   help="Exercise the whole path without driving GPIO. Note the spot will "
                        "never be visible (no actual emission), so this always aborts at "
                        "iteration 1 -- that is the expected result, and it still validates "
                        "camera setup, detection, the threaded capture-during-pulse, and the "
                        "abort paths.")
    args = p.parse_args()

    targets = find_targets(args.start_pan, args.start_tilt, wide_scan=not args.no_scan)
    if not targets:
        log.info("no detection anywhere in scan, nothing to arm for")
        return
    conf, cam_pan, cam_tilt = max(targets, key=lambda t: t[0])
    est_pan, est_tilt = nozzle_fire_angle(cam_pan, cam_tilt)

    log.info("TARGET conf=%.2f camera-converged pan=%.1f tilt=%.1f", conf, cam_pan, cam_tilt)
    log.info("Model's nozzle estimate: pan=%.1f tilt=%.1f (starting point only -- the "
             "align loop will correct it by observation)", est_pan, est_tilt)
    log.info("Awaiting approval. NOTE: approval authorizes up to %d full-power spotting "
             "pulses of %.1fs each, plus the final %.0fs shot. touch %s to proceed, %s to abort.",
             MAX_ITERS, SPOT_PULSE_S, args.dwell, FIRE_SIGNAL, ABORT_SIGNAL)

    if not wait_for_approval():
        log.info("not approved (aborted or timed out) -- nothing fired")
        return

    aim(est_pan, est_tilt)
    time.sleep(SERVO_SETTLE_S)

    picam2 = None
    controller = FireController(dry_run=args.dry_run)
    try:
        picam2 = _open_camera()
        aligned = align_loop(controller, picam2, est_pan, est_tilt)
        if aligned is None:
            log.info("alignment failed -- NOT firing the full shot")
            return
        pan, tilt = aligned

        final = detect_target_px(picam2.capture_array())
        if final is None:
            log.info("target lost right before the full shot, aborting")
            return
        final_conf, _, _ = final

        controller.arm()
        controller.begin_aim()
        fired = controller.trigger(final_conf, dwell_s=args.dwell)
        log.info("FULL SHOT at pan=%.1f tilt=%.1f conf=%.2f: %s",
                 pan, tilt, final_conf, "fired" if fired else "gate failed")
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of spot-align run")
        controller.close()
        if picam2 is not None:
            picam2.stop()


if __name__ == "__main__":
    main()
