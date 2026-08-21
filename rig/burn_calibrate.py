"""
Build the pixel <-> servo map by MEASURING where the beam actually burns.

WHY THIS, AFTER THREE OTHER APPROACHES FAILED (2026-08-14):

  1. Geometric model (FOV -> boresight -> parallax -> standoff). Every
     constant was wrong or drifted; HFOV alone was out by 4x, and errors
     compounded down the chain.
  2. Pilot beam. Blue light scatters on soil -- repeated readings at a FIXED
     servo position disagreed by 300-1100px.
  3. Pink marker on the barrel. Rigid and unambiguous, but invisible at
     firing tilt because the top face turns away from the camera.

All three tried to work out where the beam POINTS. This measures where it
LANDS. The char mark is permanent, black-on-white, cannot scatter, can be
re-photographed at leisure, and is the physical quantity we actually care
about. It is the most reliable observable available on this rig.

METHOD
Lay white matte card on the soil. Then, for each grid position:
    park -> photograph -> aim -> settle -> 1s pulse -> park -> photograph
and difference the two frames. The only thing that changed is one new dark
spot: that is where the beam went. Photographing from the PARK position
matters -- during the shot the barrel sits directly over its own mark.

The result is a table of (pan, tilt) -> (x, y). burn_lookup.py fits it and
inverts it, so a crown pixel becomes a firing angle.

WHAT THIS DOES NOT NEED TO BE: perfect. Ground that is not level shifts the
landing point by roughly 0.7mm per 1mm of height error on this geometry, and
no static calibration can fix that. It does not have to -- calibration gets
within a few mm and the correction pulse (fire briefly, compare char to
crown, adjust) absorbs the rest, including terrain, standoff drift and
backlash, without needing to know which caused what.

SAFETY
10W can IGNITE dry paper, not merely char it. Pulses are capped at
MAX_PULSE_S, the card should lie on damp soil as a heat sink, and someone
should be watching. Every pulse goes through FireController's arm/gate/
watchdog path and the pin-low guarantee.
"""
import argparse
import json
import logging
import time

import cv2
import numpy as np

from detect_and_aim import aim, capture, clamp, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX, SERVO_SETTLE_S
from fire_control import FireController

log = logging.getLogger("burn_calibrate")

CALIB_PATH = "/home/pi/paxel/rig/burn_calib.json"

MAX_PULSE_S = 1.5           # hard cap: ignition risk on dry card above this
PARK_SETTLE_S = 2.5         # park moves only need the frame steady, not precision
MANUAL_OVERRIDE_CONFIDENCE = 1.0   # no detection in this loop; operator is the gate

# A new char mark is DARKER than what was there. Differencing one-directionally
# (before minus after) ignores anything that got brighter -- shifting shadows,
# the barrel swinging through, exposure drift.
MIN_DARKENING = 40          # 0-255, how much darker the mark must be
MIN_MARK_AREA = 25          # px; smaller blobs are noise
MAX_MARK_AREA = 20000       # px; larger means something moved, not a burn


def find_new_mark(before, after):
    """Locate the char mark that appeared between two frames.

    Returns (x, y, area) or None. Works on the green channel: char is dark in
    all channels, but green has the best signal-to-noise on this sensor and
    avoids the blue channel, which any residual beam glow would dominate."""
    b = cv2.GaussianBlur(before[:, :, 1], (5, 5), 0).astype(np.int16)
    a = cv2.GaussianBlur(after[:, :, 1], (5, 5), 0).astype(np.int16)
    darker = np.clip(b - a, 0, 255).astype(np.uint8)

    _, mask = cv2.threshold(darker, MIN_DARKENING, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (MIN_MARK_AREA <= area <= MAX_MARK_AREA):
            continue
        if best is None or area > best[2]:
            best = (float(centroids[i][0]), float(centroids[i][1]), area)
    return best


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--pans", default="40,70,100,130",
                   help="Comma-separated pan angles. Must SPAN WIDER than the area the "
                        "weeds occupy -- see the grid-extent note below.")
    p.add_argument("--tilts", default="103,110,117",
                   help="Comma-separated tilt angles. Same rule: bracket the working "
                        "range on both sides.")
    p.add_argument("--pulse", type=float, default=1.0, help="Seconds per mark.")
    p.add_argument("--park-pan", type=float, default=None,
                   help="Where to swing the emitter to photograph. Defaults to "
                        "whichever end of the pan range is furthest from the grid.")
    p.add_argument("--park-tilt", type=float, default=135.0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    pulse = min(args.pulse, MAX_PULSE_S)
    if pulse < args.pulse:
        log.info("pulse capped at %.1fs (ignition risk on dry card)", MAX_PULSE_S)

    pans = [clamp(float(x), PAN_MIN, PAN_MAX) for x in args.pans.split(",")]
    tilts = [clamp(float(x), TILT_MIN, TILT_MAX) for x in args.tilts.split(",")]

    park_pan = args.park_pan
    if park_pan is None:
        mid = sum(pans) / len(pans)
        park_pan = PAN_MIN if mid > (PAN_MIN + PAN_MAX) / 2 else PAN_MAX
    park_pan = clamp(park_pan, PAN_MIN, PAN_MAX)
    park_tilt = clamp(args.park_tilt, TILT_MIN, TILT_MAX)

    grid = [(pn, tl) for tl in tilts for pn in pans]
    log.info("%d grid points x %.1fs = %.0fs total emission; parking at pan=%.0f tilt=%.0f",
             len(grid), pulse, len(grid) * pulse, park_pan, park_tilt)
    log.info("card should be WHITE, MATTE, and lying on DAMP soil")
    log.info("GRID EXTENT MATTERS: the fit is accurate INSIDE the sampled region and "
             "diverges outside it. Measured on a synthetic arc matching this rig, "
             "interior targets came back within ~1.9mm while extrapolated ones were "
             "an order of magnitude worse. Make this grid wider than the area the "
             "weeds actually sit in, so every target is an interior point.")

    def park_and_shoot_frame():
        aim(park_pan, park_tilt)
        time.sleep(PARK_SETTLE_S)
        return capture()

    samples = []
    controller = FireController(dry_run=args.dry_run)
    try:
        prev = park_and_shoot_frame()
        for idx, (pn, tl) in enumerate(grid, start=1):
            aim(pn, tl)
            time.sleep(SERVO_SETTLE_S)
            controller.arm()
            controller.begin_aim()
            fired = controller.trigger(MANUAL_OVERRIDE_CONFIDENCE, dwell_s=pulse)
            if not fired:
                log.info("[%d/%d] pan=%.0f tilt=%.0f: gate failed, aborting", idx, len(grid), pn, tl)
                return

            now = park_and_shoot_frame()
            mark = find_new_mark(prev, now)
            if mark is None:
                log.info("[%d/%d] pan=%.0f tilt=%.0f: NO MARK SEEN -- off the card, "
                         "or too faint (raise --pulse, or clean the lens)",
                         idx, len(grid), pn, tl)
            else:
                x, y, area = mark
                samples.append({"pan": pn, "tilt": tl, "x": x, "y": y, "area": area})
                log.info("[%d/%d] pan=%.0f tilt=%.0f -> mark at (%.0f, %.0f)  area=%d",
                         idx, len(grid), pn, tl, x, y, area)
            cv2.imwrite(f"/tmp/burn_{idx:02d}.jpg", now)
            prev = now
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of burn calibration")
        controller.close()

    if len(samples) < 6:
        log.info("only %d usable marks -- need at least 6 to fit. Check the card "
                 "covers the working area and the lens is clean.", len(samples))
        return

    with open(CALIB_PATH, "w") as f:
        json.dump({"samples": samples, "pulse_s": pulse,
                   "park": [park_pan, park_tilt]}, f, indent=2)
    log.info("%d marks saved to %s", len(samples), CALIB_PATH)

    xs = [s["x"] for s in samples]
    ys = [s["y"] for s in samples]
    log.info("marks span x %.0f-%.0f, y %.0f-%.0f px", min(xs), max(xs), min(ys), max(ys))
    log.info("next: burn_lookup.py fits this and turns a crown pixel into a firing angle")


if __name__ == "__main__":
    main()
