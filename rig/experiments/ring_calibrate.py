"""
Calibrate the fixed-rig ring geometry using the pilot beam. No burning.

Setup this assumes (2026-08-13): platform LEVEL, camera static on a boom at
~225mm looking straight down, emitter on pan/tilt beneath it, weeds on a ring
of radius 70-80mm around the pan axis.

What it measures, all by observation rather than assumption:
  - where the PAN AXIS falls in the image, in pixels
  - the mm-per-pixel scale at soil
  - how pan angle maps to azimuth in the image
  - how TILT maps to ring radius (operator measured 80mm at 14mm standoff,
    74mm at 8mm, 70mm flush -- this recovers the same curve in servo units)

Method: at each tilt, pulse the pilot at several pan angles and record where
the spot lands. Those spots lie on a circle centred on the pan axis, so a
least-squares circle fit gives the centre and radius directly. Repeat at a
few tilts to get radius as a function of tilt.

This deliberately replaces every constant that caused trouble earlier --
HFOV, the boresight pixel, and the empirical trims. None of them appear here.
The only inputs are servo commands and observed pixels.

SAFETY: the pilot is a low duty-cycle PWM beam. It marks nothing, but it is
still a Class 4 emitter -- eye protection applies. Pilot and FireController
both drive BCM18, so the pilot is fully released before anything fires.
"""
import argparse
import json
import logging
import math
import time

import numpy as np

import sys
from pathlib import Path

_RIG_DIR = Path(__file__).resolve().parent.parent
if str(_RIG_DIR) not in sys.path:
    sys.path.insert(0, str(_RIG_DIR))

from detect_and_aim import aim, clamp, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX
from pilot_align import Pilot, capture_short, detect_pilot_px

log = logging.getLogger("ring_calibrate")

CALIB_PATH = "/home/pi/paxel/rig/ring_calib.json"
SETTLE_S = 2.0


def fit_circle(pts):
    """Least-squares circle through >=3 points. Returns (cx, cy, r).

    Algebraic (Kasa) fit: for each point, x^2+y^2 = 2cx*x + 2cy*y + (r^2-cx^2-cy^2),
    which is linear in the unknowns, so a single lstsq solves it. Plenty
    accurate here and it cannot fail to converge the way an iterative fit can."""
    p = np.asarray(pts, dtype=float)
    x, y = p[:, 0], p[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones(len(p))])
    b = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    r = math.sqrt(max(c + cx ** 2 + cy ** 2, 0.0))
    resid = float(np.mean(np.abs(np.hypot(x - cx, y - cy) - r)))
    return cx, cy, r, resid


def sweep_at_tilt(pilot, tilt, pans):
    """Pulse the pilot at each pan angle, return [(pan, x_px, y_px), ...]."""
    out = []
    for pan in pans:
        aim(pan, tilt)
        time.sleep(SETTLE_S)
        dark = capture_short()
        pilot.on()
        time.sleep(0.35)
        lit = capture_short()
        pilot.off()
        spot = detect_pilot_px(dark, lit)
        if spot is None:
            log.info("  pan=%.1f tilt=%.1f: pilot not seen -- skipped", pan, tilt)
            continue
        sx, sy = spot[0], spot[1]
        log.info("  pan=%.1f tilt=%.1f -> spot (%.0f, %.0f)", pan, tilt, sx, sy)
        out.append((pan, sx, sy))
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--tilts", default="",
                   help="Comma-separated tilt angles to calibrate, e.g. 100,105,110. "
                        "Use the fire pose plus one either side.")
    p.add_argument("--pan-min", type=float, default=40.0)
    p.add_argument("--pan-max", type=float, default=140.0)
    p.add_argument("--pan-steps", type=int, default=6)
    p.add_argument("--duty", type=float, default=0.35)
    p.add_argument("--ring-mm", type=float, default=80.0,
                   help="Known physical ring radius in mm at the FIRST tilt listed. "
                        "Used once, to convert the pixel fit into mm/px.")
    args = p.parse_args()

    if not args.tilts:
        p.error("--tilts is required, e.g. --tilts 105,100,95")
    tilts = [clamp(float(t), TILT_MIN, TILT_MAX) for t in args.tilts.split(",")]
    pans = [clamp(args.pan_min + i * (args.pan_max - args.pan_min) / (args.pan_steps - 1),
                  PAN_MIN, PAN_MAX) for i in range(args.pan_steps)]

    log.info("calibrating %d tilt(s) x %d pan angle(s) = %d pilot pulses (no burning)",
             len(tilts), len(pans), len(tilts) * len(pans))

    pilot = Pilot(duty=args.duty)
    results = {}
    try:
        for tilt in tilts:
            log.info("=== tilt %.1f ===", tilt)
            samples = sweep_at_tilt(pilot, tilt, pans)
            if len(samples) < 3:
                log.info("tilt %.1f: only %d usable spots, need 3 -- skipping",
                         tilt, len(samples))
                continue
            cx, cy, r_px, resid = fit_circle([(s[1], s[2]) for s in samples])
            log.info("tilt %.1f: centre=(%.1f, %.1f)px  radius=%.1fpx  fit residual=%.1fpx",
                     tilt, cx, cy, r_px, resid)
            results[str(tilt)] = {
                "tilt": tilt, "cx": cx, "cy": cy, "r_px": r_px, "resid_px": resid,
                "samples": [{"pan": s[0], "x": s[1], "y": s[2]} for s in samples],
            }
    finally:
        pilot.close()

    if not results:
        log.info("no usable calibration data")
        return

    # Pan axis: average the fitted centres. Every tilt shares the same axis, so
    # spread between them is a direct check on the fit rather than a free
    # parameter.
    cxs = [v["cx"] for v in results.values()]
    cys = [v["cy"] for v in results.values()]
    axis_x, axis_y = float(np.mean(cxs)), float(np.mean(cys))
    spread = float(max(np.ptp(cxs), np.ptp(cys))) if len(cxs) > 1 else 0.0

    first = results[str(tilts[0])]
    mm_per_px = args.ring_mm / first["r_px"]

    # Pan angle -> image azimuth. Fitting the offset rather than assuming it
    # means the servo's zero does not have to line up with anything physical.
    offsets = []
    for v in results.values():
        for s in v["samples"]:
            az = math.degrees(math.atan2(s["y"] - axis_y, s["x"] - axis_x))
            offsets.append((az - s["pan"] + 180) % 360 - 180)
    az_offset = float(np.median(offsets))
    az_scatter = float(np.std(offsets))

    calib = {
        "axis_px": [axis_x, axis_y],
        "axis_spread_px": spread,
        "mm_per_px": mm_per_px,
        "azimuth_offset_deg": az_offset,
        "azimuth_scatter_deg": az_scatter,
        "tilt_to_radius_mm": {k: v["r_px"] * mm_per_px for k, v in results.items()},
        "per_tilt": results,
    }
    with open(CALIB_PATH, "w") as f:
        json.dump(calib, f, indent=2)

    log.info("")
    log.info("PAN AXIS at (%.1f, %.1f) px   [spread across tilts %.1f px]", axis_x, axis_y, spread)
    log.info("SCALE     %.4f mm/px  -> frame covers %.0f x %.0f mm",
             mm_per_px, 1280 * mm_per_px, 720 * mm_per_px)
    log.info("AZIMUTH   pan + %.1f deg = image azimuth  [scatter %.1f deg]", az_offset, az_scatter)
    for k, r_mm in calib["tilt_to_radius_mm"].items():
        log.info("TILT %s -> ring radius %.1f mm", k, r_mm)
    log.info("saved to %s", CALIB_PATH)
    if spread > 15:
        log.info("WARNING: centres disagree by %.0f px across tilts. Expected if the "
                 "platform is not level or the boom flexes -- both break the ring model.", spread)
    if az_scatter > 4:
        log.info("WARNING: azimuth scatter %.1f deg is high; suspect servo backlash. "
                 "Re-run approaching every pan angle from the same direction.", az_scatter)


if __name__ == "__main__":
    main()
