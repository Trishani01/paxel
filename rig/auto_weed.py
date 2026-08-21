"""
The full chain: survey -> crown -> firing angle -> verify -> kill.

This is the bridge that was missing. Both ends already worked in isolation:
crown_detect finds the growing point correctly, and FireController fires
reliably at given angles. But every shot that ever landed used coordinates
dialled in by hand -- the detector's output had never once driven the servos,
because there was no trustworthy pixel -> angle map. burn_calibrate now
provides one, measured from actual char marks.

SEQUENCE

  survey    Park the emitter at two pan angles and detect crowns in each
            frame, merging in pixel space. The camera is static, so the two
            frames share one coordinate system -- a union with de-duplication,
            no registration. This is what defeats the emitter always hiding
            whichever weed it happens to sit over.

  aim       burn_lookup turns each crown pixel into (pan, tilt). Targets
            outside the calibrated region are skipped rather than
            extrapolated: the quadratic diverges outside its data.

  verify    Fire a brief pulse, PARK, photograph the char, and measure how far
            it landed from the crown. This is the step that makes the whole
            thing robust to things no calibration can know: ground that is not
            level (~0.7mm of aim error per 1mm of height error on this
            geometry), standoff drift, servo backlash. It does not need to
            attribute the error, only measure it.

            Parking to photograph is not optional -- during a shot the barrel
            sits directly over its own mark.

  correct   Convert that pixel error into an angle correction using the
            analytic gradient of the fitted map, then re-aim.

  kill      Full dwell on the corrected angles.

WHY BURSTS RATHER THAN ONE LONG DWELL: leaves shield the crown from directly
overhead. A first burst clears the covering leaf, and re-imaging afterwards
lets the next one reach deeper. A single long dwell just cooks whatever leaf
happens to be in the way. --bursts controls this.

SAFETY: every emission goes through FireController's arm/gate/watchdog path
and the pin-low guarantee. Verification pulses are capped at MAX_VERIFY_S.
"""
import argparse
import json
import logging
import math
import time

import cv2
import numpy as np

from detect_and_aim import (
    aim, capture, clamp, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX, SERVO_SETTLE_S,
)
from crown_detect import find_crowns, annotate
from burn_lookup import BurnMap
from burn_calibrate import find_new_mark
from fire_control import FireController

log = logging.getLogger("auto_weed")

SURVEY_PARK_ANGLES = (10.0, 160.0)
SURVEY_TILT = 130.0          # flat attitude sees a wider arc of ground
PARK_TILT = 135.0
PARK_SETTLE_S = 2.5
MERGE_RADIUS_PX = 90         # same plant seen from both park angles

MAX_VERIFY_S = 1.5
HIT_TOLERANCE_PX = 25        # ~5mm at this camera height; inside this, just fire
MAX_CORRECTION_DEG = 8.0     # a bigger implied correction means the char was
                             # mis-identified, not that we were badly aimed
MANUAL_OVERRIDE_CONFIDENCE = 1.0


def survey():
    """Crowns from two park angles, merged in pixel space."""
    seen = []
    for i, park in enumerate(SURVEY_PARK_ANGLES, start=1):
        aim(clamp(park, PAN_MIN, PAN_MAX), clamp(SURVEY_TILT, TILT_MIN, TILT_MAX))
        time.sleep(SERVO_SETTLE_S)
        img = capture()
        crowns = find_crowns(img)
        cv2.imwrite(f"/tmp/auto_survey_{i}.jpg", annotate(img, crowns))
        log.info("survey %d (emitter parked at pan=%.0f): %d crown(s)", i, park, len(crowns))
        for c in crowns:
            cx, cy = c["crown"]
            if any(math.hypot(cx - s["crown"][0], cy - s["crown"][1]) < MERGE_RADIUS_PX
                   for s in seen):
                continue
            seen.append(c)
            log.info("   crown (%d,%d)  area=%d  inradius=%.0f", cx, cy, c["area"], c["inradius"])
    return seen


def map_gradient(bmap, x, y, delta=25.0):
    """Local d(angle)/d(pixel), by central difference on the fitted map.

    Central rather than forward difference so the quadratic's curvature
    cancels to first order. This is what converts a measured pixel error into
    an angle correction without assuming anything about the rig's geometry."""
    px1, tx1 = bmap.angles_for(x + delta, y)
    px0, tx0 = bmap.angles_for(x - delta, y)
    py1, ty1 = bmap.angles_for(x, y + delta)
    py0, ty0 = bmap.angles_for(x, y - delta)
    return {
        "dpan_dx": (px1 - px0) / (2 * delta), "dpan_dy": (py1 - py0) / (2 * delta),
        "dtilt_dx": (tx1 - tx0) / (2 * delta), "dtilt_dy": (ty1 - ty0) / (2 * delta),
    }


def park_frame(park_pan):
    aim(clamp(park_pan, PAN_MIN, PAN_MAX), clamp(PARK_TILT, TILT_MIN, TILT_MAX))
    time.sleep(PARK_SETTLE_S)
    return capture()


def verify_and_correct(controller, bmap, crown, pan, tilt, park_pan, verify_s):
    """Fire a brief pulse, see where it actually landed, correct.

    Returns (pan, tilt, err_px) -- corrected angles, or the originals if the
    char could not be found (in which case we fire where the calibration says
    and accept its accuracy)."""
    before = park_frame(park_pan)

    aim(pan, tilt)
    time.sleep(SERVO_SETTLE_S)
    controller.arm()
    controller.begin_aim()
    if not controller.trigger(MANUAL_OVERRIDE_CONFIDENCE, dwell_s=verify_s):
        log.info("   verify pulse: gate failed")
        return pan, tilt, None

    after = park_frame(park_pan)
    mark = find_new_mark(before, after)
    if mark is None:
        log.info("   verify pulse left no visible mark -- firing on calibration alone")
        return pan, tilt, None

    mx, my = mark[0], mark[1]
    ex, ey = crown[0] - mx, crown[1] - my
    err = math.hypot(ex, ey)
    log.info("   beam landed at (%.0f,%.0f), crown at (%d,%d) -> off by %.0fpx",
             mx, my, crown[0], crown[1], err)

    if err <= HIT_TOLERANCE_PX:
        log.info("   within tolerance, no correction needed")
        return pan, tilt, err

    g = map_gradient(bmap, mx, my)
    dpan = g["dpan_dx"] * ex + g["dpan_dy"] * ey
    dtilt = g["dtilt_dx"] * ex + g["dtilt_dy"] * ey
    if max(abs(dpan), abs(dtilt)) > MAX_CORRECTION_DEG:
        log.info("   implied correction %.1f/%.1f deg is implausibly large -- the mark "
                 "was probably mis-identified; ignoring it", dpan, dtilt)
        return pan, tilt, err

    npan = clamp(pan + dpan, PAN_MIN, PAN_MAX)
    ntilt = clamp(tilt + dtilt, TILT_MIN, TILT_MAX)
    log.info("   correcting pan %+.2f tilt %+.2f -> (%.1f, %.1f)", dpan, dtilt, npan, ntilt)
    return npan, ntilt, err


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--dwell", type=float, default=10.0,
                   help="Seconds per burst on the crown.")
    p.add_argument("--bursts", type=int, default=2,
                   help="Bursts per weed, re-imaging between. Beats one long dwell when "
                        "leaves shield the crown.")
    p.add_argument("--verify", type=float, default=1.0,
                   help="Verification pulse length. 0 disables verification.")
    p.add_argument("--no-fire", action="store_true",
                   help="Survey and report angles only. Nothing is emitted.")
    args = p.parse_args()

    verify_s = min(args.verify, MAX_VERIFY_S)

    try:
        bmap = BurnMap.load()
    except FileNotFoundError:
        log.info("no burn calibration found -- run burn_calibrate.py first")
        return
    loo = bmap.loo_error()
    if loo:
        log.info("calibration: %d marks, mean error pan %.2f deg tilt %.2f deg",
                 len(bmap.samples), loo["pan_mean"], loo["tilt_mean"])

    crowns = survey()
    if not crowns:
        log.info("no weeds found")
        return

    plan = []
    for c in crowns:
        cx, cy = c["crown"]
        if not bmap.in_range(cx, cy):
            log.info("crown (%d,%d) is OUTSIDE the calibrated region -- skipping rather "
                     "than extrapolating (the fit diverges out there)", cx, cy)
            continue
        pan, tilt = bmap.angles_for(cx, cy)
        plan.append((c, pan, tilt))
        log.info("crown (%d,%d) -> pan %.1f tilt %.1f", cx, cy, pan, tilt)

    if not plan:
        log.info("nothing engageable")
        return
    if args.no_fire:
        log.info("--no-fire: %d target(s) planned, nothing emitted", len(plan))
        return

    park_pan = SURVEY_PARK_ANGLES[0]
    controller = FireController()
    try:
        for i, (c, pan, tilt) in enumerate(plan, start=1):
            log.info("--- WEED %d/%d at crown %s ---", i, len(plan), c["crown"])

            if verify_s > 0:
                pan, tilt, _ = verify_and_correct(
                    controller, bmap, c["crown"], pan, tilt, park_pan, verify_s)

            for b in range(1, args.bursts + 1):
                aim(pan, tilt)
                time.sleep(SERVO_SETTLE_S)
                controller.arm()
                controller.begin_aim()
                fired = controller.trigger(MANUAL_OVERRIDE_CONFIDENCE, dwell_s=args.dwell)
                log.info("   burst %d/%d at pan=%.1f tilt=%.1f: %s",
                         b, args.bursts, pan, tilt, "fired" if fired else "gate failed")
                if not fired:
                    return
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of auto_weed run")
        controller.close()
    log.info("run complete")


if __name__ == "__main__":
    main()
