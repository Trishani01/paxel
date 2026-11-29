"""
Drive the target onto the boresight pixel by closed-loop camera feedback,
then fire once. No firing during alignment.

Why (2026-08-11): open-loop aiming keeps missing because the servo-move
calculation depends on HFOV/VFOV, and those constants are wrong for this
capture path. Evidence: identical 3deg commands produced 21px then 37px of
image motion (not linear -- mechanical slop), and hitting targets required a
+15.7deg pan trim, which at HFOV=16.4 is ~1225px, while the boresight itself
was re-measured as having drifted only 31px. So the boresight is sound and
the conversion from pixels to degrees is not.

This sidesteps the constants entirely. It measures the ACTUAL degrees-per-
pixel response from its own moves:

    aim -> capture -> where is the target? -> how far from the boresight? ->
    move -> did it move as much as expected? -> update gain -> repeat

Because it closes the loop on observation, it is immune to wrong FOV values,
servo nonlinearity, backlash, and rig repositioning. It needs no calibration
constants beyond the boresight pixel, which is measured directly by
spot_probe.py.

The initial gain is only a starting guess; after the first move it is
replaced by the measured value. A damping factor below 1 keeps it from
oscillating when the gain estimate is still poor.
"""
import argparse
import logging
import math
import os
import time

import sys
from pathlib import Path

_RIG_DIR = Path(__file__).resolve().parent.parent
if str(_RIG_DIR) not in sys.path:
    sys.path.insert(0, str(_RIG_DIR))

from detect_and_aim import (
    find_targets, aim, capture, clamp,
    PAN_CENTER, TILT_CENTER, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX,
    HFOV, VFOV, BORESIGHT_PX_X, BORESIGHT_PX_Y, SERVO_SETTLE_S,
)
from spot_align_fire import detect_target_px
from fire_control import FireController, MAX_DWELL_S

log = logging.getLogger("aim_converge")

FIRE_SIGNAL = "/tmp/fire_now"
ABORT_SIGNAL = "/tmp/fire_abort"
WAIT_TIMEOUT_S = 180.0

MAX_ITERS = 6
HIT_TOLERANCE_PX = 25.0
DAMPING = 0.7
MAX_STEP_DEG = 25.0

# Starting guesses only -- replaced by measurement after the first move.
INIT_PAN_GAIN = HFOV / 1280.0
INIT_TILT_GAIN = VFOV / 720.0
GAIN_LO, GAIN_HI = 1e-4, 2.0   # deg/px sanity bounds


def converge(pan, tilt):
    """Iteratively move so the target lands on the boresight pixel.
    Returns (pan, tilt, conf) once converged, or None."""
    pan_gain, tilt_gain = INIT_PAN_GAIN, INIT_TILT_GAIN
    prev = None

    for i in range(1, MAX_ITERS + 1):
        aim(pan, tilt)
        time.sleep(SERVO_SETTLE_S)
        det = detect_target_px(capture())
        if det is None:
            log.info("iter %d: target not detected at pan=%.1f tilt=%.1f", i, pan, tilt)
            return None
        conf, tx, ty = det

        ex = BORESIGHT_PX_X - tx     # +ve: target must move RIGHT in frame
        ey = BORESIGHT_PX_Y - ty     # +ve: target must move DOWN in frame
        err = math.hypot(ex, ey)
        log.info("iter %d: at (%.1f,%.1f) target=(%.0f,%.0f) boresight=(%.0f,%.0f) "
                 "err=(%.0f,%.0f)=%.0fpx conf=%.2f",
                 i, pan, tilt, tx, ty, BORESIGHT_PX_X, BORESIGHT_PX_Y, ex, ey, err, conf)

        if err <= HIT_TOLERANCE_PX:
            log.info("CONVERGED after %d iteration(s): %.0fpx from boresight", i, err)
            return pan, tilt, conf

        # Measure the real gain from the previous move: how many degrees did
        # it take to shift the target by how many pixels? Free calibration,
        # and it adapts to whatever the rig is actually doing.
        if prev is not None:
            pex, pey, dpan, dtilt = prev
            moved_x, moved_y = pex - ex, pey - ey
            if abs(moved_x) > 3.0 and abs(dpan) > 1e-6:
                pan_gain = clamp(abs(dpan / moved_x), GAIN_LO, GAIN_HI)
            if abs(moved_y) > 3.0 and abs(dtilt) > 1e-6:
                tilt_gain = clamp(abs(dtilt / moved_y), GAIN_LO, GAIN_HI)
            log.info("       measured gain: pan %.4f deg/px, tilt %.4f deg/px",
                     pan_gain, tilt_gain)

        # Signs established empirically 2026-08-11 (pan 57/60/63 -> x
        # 191/212/249, tilt 102/105/108 -> y 194/196/220): increasing pan
        # moves the target RIGHT in frame, increasing tilt moves it DOWN.
        dpan = clamp(ex * pan_gain * DAMPING, -MAX_STEP_DEG, MAX_STEP_DEG)
        dtilt = clamp(ey * tilt_gain * DAMPING, -MAX_STEP_DEG, MAX_STEP_DEG)

        new_pan = clamp(pan + dpan, PAN_MIN, PAN_MAX)
        new_tilt = clamp(tilt + dtilt, TILT_MIN, TILT_MAX)
        log.info("       moving pan %+.2f tilt %+.2f -> (%.1f, %.1f)",
                 dpan, dtilt, new_pan, new_tilt)
        prev = (ex, ey, new_pan - pan, new_tilt - tilt)
        pan, tilt = new_pan, new_tilt

    log.info("did not converge in %d iterations", MAX_ITERS)
    return None


def wait_for_approval():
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
    p.add_argument("--no-scan", action="store_true")
    args = p.parse_args()

    targets = find_targets(args.start_pan, args.start_tilt, wide_scan=not args.no_scan)
    if not targets:
        log.info("no detection anywhere in scan")
        return
    conf, pan, tilt = max(targets, key=lambda t: t[0])
    log.info("starting from conf=%.2f pan=%.1f tilt=%.1f", conf, pan, tilt)

    result = converge(pan, tilt)
    if result is None:
        log.info("alignment failed -- NOT firing")
        return
    fpan, ftilt, fconf = result

    log.info("READY to fire at pan=%.1f tilt=%.1f conf=%.2f -- touch %s to fire, %s to abort",
             fpan, ftilt, fconf, FIRE_SIGNAL, ABORT_SIGNAL)
    if not wait_for_approval():
        log.info("not approved -- nothing fired")
        return

    controller = FireController()
    try:
        controller.arm()
        controller.begin_aim()
        fired = controller.trigger(fconf, dwell_s=args.dwell)
        log.info("FIRED at pan=%.1f tilt=%.1f" if fired else "gate failed", fpan, ftilt)
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of run")
        controller.close()


if __name__ == "__main__":
    main()
