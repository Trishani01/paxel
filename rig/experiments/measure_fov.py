"""
Measure the camera's real HFOV/VFOV. No laser, no firing -- camera only.

Why this exists (2026-08-11): HFOV=16.4 / VFOV=9.2 came from the ORIGINAL
bench rig and the hardware notes warn they are capture-mode dependent. They
are now demonstrably inconsistent with directly measured evidence: the beam
spot was photographed at pixel y=216, yet the tilt trim needed to actually
hit targets is -5.8deg, which at VFOV=9.2 works out to 454px -- folding that
into the boresight would place the beam's impact at y=-238, off the top of a
frame where we have a photograph of it at y=216. Both cannot be true, and a
wrong FOV would also explain why the near-centre re-check keeps losing
targets after the aim move.

Method: point at a scene, capture, rotate a known number of degrees, capture
again, and measure how far the image actually shifted using phase
correlation (subpixel, robust to lighting, no feature matching needed).

    FOV = step_degrees * frame_dimension_px / measured_shift_px

Repeated over several steps in both directions and averaged, so a single bad
frame or a servo that under-travels on one step doesn't set the answer.

Steps are kept small and centred, well inside PAN/TILT limits -- this only
needs a few degrees of clean travel, not a full sweep.
"""
import argparse
import logging
import time

import cv2
import numpy as np

import sys
from pathlib import Path

_RIG_DIR = Path(__file__).resolve().parent.parent
if str(_RIG_DIR) not in sys.path:
    sys.path.insert(0, str(_RIG_DIR))

from detect_and_aim import aim, clamp, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX, HFOV, VFOV
from spot_align_fire import _open_camera

log = logging.getLogger("measure_fov")

SETTLE_S = 2.5   # generous: a mis-measured shift here corrupts the result


# The laser barrel occupies roughly the bottom two-thirds of the frame and is
# rigidly bolted to the camera, so it does NOT move relative to it. A first
# attempt correlating whole frames returned ~0.2px for a commanded 2deg,
# because the static barrel dominated the correlation. Restrict to the strip
# of real ground visible above it.
ROI_TOP = 0
ROI_BOTTOM = 210


def _gray(frame, roi_bottom=ROI_BOTTOM):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.ascontiguousarray(g[ROI_TOP:roi_bottom, :])


def measure_axis(picam2, axis, base_pan, base_tilt, step, n_steps, roi_bottom):
    """Returns a list of (degrees_moved, pixels_shifted) samples."""
    samples = []
    for i in range(n_steps):
        a0 = i * step
        a1 = (i + 1) * step

        for a, label in ((a0, "from"), (a1, "to")):
            pan = base_pan + (a if axis == "pan" else 0)
            tilt = base_tilt + (a if axis == "tilt" else 0)
            aim(clamp(pan, PAN_MIN, PAN_MAX), clamp(tilt, TILT_MIN, TILT_MAX))
            time.sleep(SETTLE_S)
            frame = _gray(picam2.capture_array(), roi_bottom)
            if label == "from":
                first = frame
            else:
                second = frame

        # phaseCorrelate returns (dx, dy) shift of `second` relative to `first`
        (dx, dy), response = cv2.phaseCorrelate(first, second)
        shift = abs(dx) if axis == "pan" else abs(dy)
        log.info("  %s %+.1fdeg -> %+.1fdeg: dx=%.1f dy=%.1f px (confidence %.2f)",
                 axis, a0, a1, dx, dy, response)
        if response < 0.05:
            log.info("    low correlation confidence -- discarding this sample")
            continue
        if shift < 2.0:
            log.info("    shift too small to trust -- discarding this sample")
            continue
        samples.append((abs(step), shift))
    return samples


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--pan", type=float, default=90.0, help="Base pan to measure around.")
    p.add_argument("--tilt", type=float, default=110.0, help="Base tilt to measure around.")
    p.add_argument("--step", type=float, default=1.0,
                   help="Degrees per step. Kept small because the usable ROI is only "
                        "~210px tall -- too large a tilt step scrolls the scene out of it "
                        "and destroys the correlation.")
    p.add_argument("--steps", type=int, default=4, help="Number of steps per axis.")
    p.add_argument("--roi-bottom", type=int, default=ROI_BOTTOM,
                   help="Bottom row of the ground strip, i.e. where the barrel starts.")
    args = p.parse_args()

    picam2 = _open_camera()
    try:
        h, w = picam2.capture_array().shape[:2]
        log.info("correlating only rows %d-%d (ground strip above the barrel)", ROI_TOP, args.roi_bottom)
        log.info("frame is %dx%d; current constants HFOV=%.1f VFOV=%.1f", w, h, HFOV, VFOV)

        for axis, dim, current in (("pan", w, HFOV), ("tilt", h, VFOV)):
            log.info("=== %s ===", axis.upper())
            samples = measure_axis(picam2, axis, args.pan, args.tilt, args.step, args.steps, args.roi_bottom)
            if not samples:
                log.info("%s: no usable samples", axis)
                continue
            fovs = [deg * dim / px for deg, px in samples]
            mean = sum(fovs) / len(fovs)
            log.info("%s: per-sample FOV estimates %s",
                     axis, ", ".join(f"{f:.1f}" for f in fovs))
            log.info("%s: MEASURED FOV = %.1f deg  (currently coded: %.1f)",
                     axis, mean, current)
    finally:
        picam2.stop()


if __name__ == "__main__":
    main()
