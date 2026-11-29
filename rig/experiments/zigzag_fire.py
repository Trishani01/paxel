"""
Scan, then fire a zigzag pattern over the target area.

Operator's call (2026-08-11): rather than keep chasing exact aim, cover the
crown by sweeping a small raster across it. This trades precision for
coverage -- it hits the centre by going over it rather than by aiming at it.

Honest tradeoffs, so this isn't mistaken for a solution to the aiming problem:
  - It burns everything inside the swept box, not just the weed. Fine on a
    bench with one target and bare soil; not fine beside a crop.
  - Total dwell is the sum over all points, so it is far more energy on the
    ground than a single aimed shot.
  - It hides the calibration error rather than fixing it, so accuracy will not
    improve on its own from here.

Each point is a separate FireController shot with its own short dwell, so
every one of them still passes through the arm/gate/watchdog path and the
pin-low guarantee -- this is not one long continuous emission.
"""
import argparse
import logging
import time

import sys
from pathlib import Path

_RIG_DIR = Path(__file__).resolve().parent.parent
if str(_RIG_DIR) not in sys.path:
    sys.path.insert(0, str(_RIG_DIR))

from detect_and_aim import find_targets, aim, clamp, PAN_CENTER, TILT_CENTER, \
    PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX, SERVO_SETTLE_S
from fire_control import FireController

log = logging.getLogger("zigzag_fire")

MANUAL_OVERRIDE_CONFIDENCE = 1.0
SETTLE_BETWEEN_S = 1.0   # short: these are small moves, not full slews


def zigzag_points(pan, tilt, pan_span, tilt_span, cols, rows):
    """Raster over the box, reversing direction each row so the path is a
    zigzag rather than a comb -- avoids a long travel move between rows."""
    pts = []
    for r in range(rows):
        t = tilt + (tilt_span * (r / max(rows - 1, 1) - 0.5) * 2) if rows > 1 else tilt
        cs = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        for c in cs:
            p = pan + (pan_span * (c / max(cols - 1, 1) - 0.5) * 2) if cols > 1 else pan
            pts.append((clamp(p, PAN_MIN, PAN_MAX), clamp(t, TILT_MIN, TILT_MAX)))
    return pts


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--pan", type=float, default=None, help="Centre pan; omit to scan for one.")
    p.add_argument("--tilt", type=float, default=None, help="Centre tilt; omit to scan for one.")
    p.add_argument("--start-pan", type=float, default=PAN_CENTER)
    p.add_argument("--start-tilt", type=float, default=TILT_CENTER)
    p.add_argument("--pan-span", type=float, default=4.0, help="+/- degrees in pan.")
    p.add_argument("--tilt-span", type=float, default=2.0, help="+/- degrees in tilt.")
    p.add_argument("--cols", type=int, default=3)
    p.add_argument("--rows", type=int, default=3)
    p.add_argument("--dwell", type=float, default=4.0, help="Seconds per point.")
    args = p.parse_args()

    if args.pan is None or args.tilt is None:
        targets = find_targets(args.start_pan, args.start_tilt, wide_scan=True)
        if not targets:
            log.info("no detection anywhere in scan")
            return
        conf, pan, tilt = max(targets, key=lambda t: t[0])
        log.info("scan found conf=%.2f at pan=%.1f tilt=%.1f", conf, pan, tilt)
    else:
        pan, tilt = args.pan, args.tilt
        log.info("using supplied centre pan=%.1f tilt=%.1f", pan, tilt)

    pts = zigzag_points(pan, tilt, args.pan_span, args.tilt_span, args.cols, args.rows)
    total = len(pts) * args.dwell
    log.info("zigzag: %d points, %.1fs each, %.0fs total emission over a "
             "+/-%.1fdeg x +/-%.1fdeg box", len(pts), args.dwell, total,
             args.pan_span, args.tilt_span)

    controller = FireController()
    try:
        for i, (p_, t_) in enumerate(pts, start=1):
            aim(p_, t_)
            time.sleep(SETTLE_BETWEEN_S)
            controller.arm()
            controller.begin_aim()
            fired = controller.trigger(MANUAL_OVERRIDE_CONFIDENCE, dwell_s=args.dwell)
            log.info("point %d/%d at pan=%.1f tilt=%.1f: %s",
                     i, len(pts), p_, t_, "fired" if fired else "gate failed")
            if not fired:
                return
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of zigzag")
        controller.close()


if __name__ == "__main__":
    main()
