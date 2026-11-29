"""
Before calibrating: can the camera actually see the whole working arc?

Fires one pulse at each corner of the intended pan/tilt range onto white card
and reports where each mark landed, with margin to the frame edge. This is the
definitive test, because it measures where the beam GOES rather than where
geometry says it should -- the same reason burn_calibrate exists.

Run this BEFORE burn_calibrate. If a corner lands off-frame or hard against an
edge, the calibration grid built over that range will contain unusable points,
and worse, every real target becomes an extrapolated one (the quadratic fit
diverges outside its data). Cheaper to find that in 4 pulses than 12.

WHY MARGIN MATTERS, NOT JUST "IN FRAME": the calibration grid has to extend
BEYOND where the weeds sit, so that targets are interior points. A corner
sitting 10px from the edge technically passes but leaves nowhere for the grid
to extend to. MIN_MARGIN_PX is the threshold for that.

SAFETY: 4 pulses at MAX_PULSE_S. White card on damp soil, someone watching --
10W can ignite dry paper.
"""
import argparse
import logging
import time

import cv2

import sys
from pathlib import Path

_RIG_DIR = Path(__file__).resolve().parent.parent
if str(_RIG_DIR) not in sys.path:
    sys.path.insert(0, str(_RIG_DIR))

from detect_and_aim import aim, capture, clamp, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX, SERVO_SETTLE_S
from burn_calibrate import find_new_mark, MAX_PULSE_S, PARK_SETTLE_S
from fire_control import FireController

log = logging.getLogger("check_coverage")

MIN_MARGIN_PX = 80          # room for the calibration grid to extend past the weeds
MANUAL_OVERRIDE_CONFIDENCE = 1.0


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--pan-min", type=float, required=True, help="One end of the working arc.")
    p.add_argument("--pan-max", type=float, required=True, help="The other end.")
    p.add_argument("--tilt-min", type=float, required=True)
    p.add_argument("--tilt-max", type=float, required=True)
    p.add_argument("--pulse", type=float, default=1.0)
    p.add_argument("--park-pan", type=float, default=None)
    p.add_argument("--park-tilt", type=float, default=135.0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    pulse = min(args.pulse, MAX_PULSE_S)
    pmin = clamp(args.pan_min, PAN_MIN, PAN_MAX)
    pmax = clamp(args.pan_max, PAN_MIN, PAN_MAX)
    tmin = clamp(args.tilt_min, TILT_MIN, TILT_MAX)
    tmax = clamp(args.tilt_max, TILT_MIN, TILT_MAX)

    park_pan = args.park_pan
    if park_pan is None:
        park_pan = PAN_MIN if (pmin + pmax) / 2 > (PAN_MIN + PAN_MAX) / 2 else PAN_MAX
    park_pan = clamp(park_pan, PAN_MIN, PAN_MAX)
    park_tilt = clamp(args.park_tilt, TILT_MIN, TILT_MAX)

    corners = [(pmin, tmin), (pmax, tmin), (pmin, tmax), (pmax, tmax)]
    log.info("testing 4 corners of pan %.0f-%.0f, tilt %.0f-%.0f (%d pulses x %.1fs)",
             pmin, pmax, tmin, tmax, len(corners), pulse)

    def park_frame():
        aim(park_pan, park_tilt)
        time.sleep(PARK_SETTLE_S)
        return capture()

    results = []
    controller = FireController(dry_run=args.dry_run)
    try:
        prev = park_frame()
        h, w = prev.shape[:2]
        log.info("frame is %dx%d px", w, h)

        for pn, tl in corners:
            aim(pn, tl)
            time.sleep(SERVO_SETTLE_S)
            controller.arm()
            controller.begin_aim()
            if not controller.trigger(MANUAL_OVERRIDE_CONFIDENCE, dwell_s=pulse):
                log.info("pan=%.0f tilt=%.0f: gate failed", pn, tl)
                return
            now = park_frame()
            mark = find_new_mark(prev, now)
            results.append((pn, tl, mark))
            if mark is None:
                log.info("pan=%.0f tilt=%.0f -> NO MARK (off card, off frame, or too faint)",
                         pn, tl)
            else:
                x, y = mark[0], mark[1]
                margin = min(x, y, w - x, h - y)
                verdict = "OK" if margin >= MIN_MARGIN_PX else "TIGHT"
                log.info("pan=%.0f tilt=%.0f -> (%.0f, %.0f)  margin %.0fpx  %s",
                         pn, tl, x, y, margin, verdict)
            prev = now
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of coverage check")
        controller.close()

    seen = [r for r in results if r[2] is not None]
    if len(seen) < 4:
        log.info("VERDICT: %d/4 corners visible -- do NOT calibrate over this range. "
                 "Either narrow the pan/tilt range, re-aim the camera, or check the "
                 "card covers the whole area.", len(seen))
        return

    xs = [r[2][0] for r in seen]
    ys = [r[2][1] for r in seen]
    worst = min(min(xs), min(ys), w - max(xs), h - max(ys))
    log.info("corners span x %.0f-%.0f, y %.0f-%.0f px; worst edge margin %.0fpx",
             min(xs), max(xs), min(ys), max(ys), worst)
    if worst >= MIN_MARGIN_PX:
        log.info("VERDICT: all 4 corners visible with room to spare -- safe to run "
                 "burn_calibrate over this range.")
    else:
        log.info("VERDICT: corners are visible but only %.0fpx from the edge. The "
                 "calibration grid needs to extend BEYOND the weeds, and there is no "
                 "room. Rotate the sensor so its long axis lies across the arc, or "
                 "narrow the working range.", worst)


if __name__ == "__main__":
    main()
