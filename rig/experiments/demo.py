"""
Demo: survey from the overhead camera, then engage each weed by visual
servoing on the pilot beam.

WHY NOT A GLOBAL CALIBRATION (tried and rejected 2026-08-14): the intended
design was to pulse the pilot around the ring, fit a circle, and get a
pixel->servo map in one shot. It does not survive contact with this rig --
the emitter occludes a wedge of ground from the camera's viewpoint, so at
many pan angles the impact point is simply not visible and the spot detector
latches onto whatever is brightest instead. Two calibration runs produced
circle-fit residuals of 60-150px, fitted centres disagreeing by 300-700px,
and repeated "spots" at a fixed pixel regardless of pan. A global fit built
on intermittent observations is worse than no fit, because it is confidently
wrong.

WHAT THIS DOES INSTEAD: closes the loop per target, which only requires the
beam to be visible NEAR the target -- true by construction, since that is
where we are driving it.

  survey   park the emitter at two pan angles, detect crowns in each frame,
           merge in pixel space. The camera never moves, so detections from
           different frames share one coordinate system: no stitching, no
           registration, just a union with de-duplication. This is what beats
           the emitter always hiding one weed.

  engage   for each crown: pulse the pilot, find the spot, move to reduce
           (crown - spot) in pixels, repeat. The loop MEASURES its own
           degrees-per-pixel from how far the spot actually moved, so it
           needs no FOV, no boresight, and no trims -- the constants that
           caused every aiming failure on the old rig.

  fire     only once the spot is within tolerance of the crown.

SAFETY: the pilot is low duty-cycle PWM -- it marks nothing but is still a
Class 4 emitter, so eye protection applies throughout. Pilot and
FireController share BCM18, so the pilot is always released before firing.
Every shot goes through the arm/gate/watchdog path.
"""
import argparse
import logging
import math
import time

import cv2

import sys
from pathlib import Path

_RIG_DIR = Path(__file__).resolve().parent.parent
if str(_RIG_DIR) not in sys.path:
    sys.path.insert(0, str(_RIG_DIR))

from detect_and_aim import aim, capture, clamp, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX, SERVO_SETTLE_S
from crown_detect import find_crowns, annotate
from pilot_align import Pilot, capture_short, detect_pilot_px
from fire_control import FireController

log = logging.getLogger("demo")

# Pilot: low duty gives a COMPACT spot. Measured 2026-08-14 -- at 0.35 the
# beam floods ~95k pixels of diffuse blue and the centroid is meaningless;
# at 0.02-0.12 the core is 170-680px and repeatable to ~10px.
PILOT_DUTY = 0.06

SURVEY_PARK_ANGLES = (10.0, 160.0)   # emitter parked clear at each end
SURVEY_TILT = 120.0
MERGE_RADIUS_PX = 90                 # same plant seen in both survey frames

MAX_ITERS = 8
HIT_TOLERANCE_PX = 30
SPOT_SAMPLES = 3        # median of N. Measured 2026-08-14: at a FIXED servo
                        # position the detector flip-flopped between two blue
                        # regions ~530px apart, so single readings made the
                        # loop chase noise. A median of 3 collapses that.
SPOT_JUMP_LIMIT_PX = 260   # reject a reading that leaps this far from the last
                           # one; the beam cannot move that fast between
                           # iterations, so such a reading is a different blob
DAMPING = 0.6
MAX_STEP_DEG = 12.0
INIT_GAIN = 0.02                     # deg/px starting guess; measured after move 1
GAIN_LO, GAIN_HI = 0.002, 0.30
MIN_PIXELS_TO_TRUST_GAIN = 25        # below this the move is inside servo
                                     # backlash and the implied gain is garbage


def survey():
    """Detect crowns from two park angles, merged in pixel space."""
    seen = []
    for i, park in enumerate(SURVEY_PARK_ANGLES, start=1):
        aim(park, SURVEY_TILT)
        time.sleep(SERVO_SETTLE_S)
        img = capture()
        crowns = find_crowns(img)
        cv2.imwrite(f"/tmp/survey_{i}.jpg", annotate(img, crowns))
        log.info("survey %d (emitter parked at pan=%.0f): %d crown(s)", i, park, len(crowns))
        for c in crowns:
            cx, cy = c["crown"]
            dup = any(math.hypot(cx - s["crown"][0], cy - s["crown"][1]) < MERGE_RADIUS_PX
                      for s in seen)
            if dup:
                log.info("   crown (%d,%d) already seen -- merged", cx, cy)
                continue
            seen.append(c)
            log.info("   NEW crown (%d,%d) area=%d inradius=%.0f", cx, cy, c["area"], c["inradius"])
    return seen


def engage(pilot, crown_px, pan, tilt):
    """Servo the pilot spot onto the crown. Returns (pan, tilt) or None."""
    tx, ty = crown_px
    gain = INIT_GAIN
    prev = None

    for i in range(1, MAX_ITERS + 1):
        aim(pan, tilt)
        time.sleep(SERVO_SETTLE_S)

        reads = []
        for _ in range(SPOT_SAMPLES):
            dark = capture_short()
            pilot.on()
            time.sleep(0.35)
            lit = capture_short()
            pilot.off()
            sp = detect_pilot_px(dark, lit)
            if sp is not None:
                reads.append((sp[0], sp[1]))
            time.sleep(0.2)
        if not reads:
            log.info("  iter %d: pilot not visible at pan=%.1f tilt=%.1f", i, pan, tilt)
            return None
        sx = float(sorted(r[0] for r in reads)[len(reads) // 2])
        sy = float(sorted(r[1] for r in reads)[len(reads) // 2])
        spread = max(math.hypot(r[0] - sx, r[1] - sy) for r in reads)
        if spread > SPOT_JUMP_LIMIT_PX:
            log.info("  iter %d: spot readings disagree by %.0fpx -- unstable, using median anyway",
                     i, spread)

        ex, ey = tx - sx, ty - sy
        err = math.hypot(ex, ey)
        log.info("  iter %d: pan=%.1f tilt=%.1f  spot=(%.0f,%.0f) crown=(%d,%d) err=%.0fpx",
                 i, pan, tilt, sx, sy, tx, ty, err)

        if err <= HIT_TOLERANCE_PX:
            log.info("  ALIGNED: %.0fpx from crown", err)
            return pan, tilt

        if prev is not None:
            pex, pey, dp, dt = prev
            moved = math.hypot(pex - ex, pey - ey)
            if moved > MIN_PIXELS_TO_TRUST_GAIN:
                commanded = math.hypot(dp, dt)
                if commanded > 1e-6:
                    gain = clamp(commanded / moved, GAIN_LO, GAIN_HI)
                    log.info("        measured gain %.4f deg/px", gain)
            else:
                log.info("        move produced only %.0fpx -- inside backlash, "
                         "keeping previous gain", moved)

        # Signs measured on this rig: +pan moves image content right, +tilt down.
        dpan = clamp(-ex * gain * DAMPING, -MAX_STEP_DEG, MAX_STEP_DEG)
        dtilt = clamp(-ey * gain * DAMPING, -MAX_STEP_DEG, MAX_STEP_DEG)
        npan = clamp(pan + dpan, PAN_MIN, PAN_MAX)
        ntilt = clamp(tilt + dtilt, TILT_MIN, TILT_MAX)
        prev = (ex, ey, npan - pan, ntilt - tilt)
        pan, tilt = npan, ntilt

    log.info("  did not converge in %d iterations", MAX_ITERS)
    return None


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--dwell", type=float, default=20.0)
    p.add_argument("--duty", type=float, default=PILOT_DUTY)
    p.add_argument("--start-pan", type=float, default=90.0)
    p.add_argument("--start-tilt", type=float, default=SURVEY_TILT)
    p.add_argument("--no-fire", action="store_true", help="Align only; never fire.")
    args = p.parse_args()

    crowns = survey()
    if not crowns:
        log.info("no weeds found")
        return
    log.info("SURVEY COMPLETE: %d weed(s) to engage", len(crowns))

    pilot = Pilot(duty=args.duty)
    aligned = []
    try:
        for i, c in enumerate(crowns, start=1):
            log.info("--- engaging weed %d/%d at crown %s ---", i, len(crowns), c["crown"])
            res = engage(pilot, c["crown"], args.start_pan, args.start_tilt)
            if res is None:
                log.info("  weed %d: alignment failed, skipping", i)
                continue
            aligned.append((i, c, res))
    finally:
        pilot.close()     # release BCM18 before the fire controller claims it

    if args.no_fire:
        for i, c, (pn, tl) in aligned:
            log.info("--no-fire: weed %d aligned at pan=%.1f tilt=%.1f", i, pn, tl)
        return

    controller = FireController()
    try:
        for i, c, (pn, tl) in aligned:
            aim(pn, tl)
            time.sleep(SERVO_SETTLE_S)
            controller.arm()
            controller.begin_aim()
            fired = controller.trigger(1.0, dwell_s=args.dwell)
            log.info("WEED %d: %s at pan=%.1f tilt=%.1f", i,
                     "FIRED" if fired else "gate failed", pn, tl)
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of demo")
        controller.close()


if __name__ == "__main__":
    main()
