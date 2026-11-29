"""
One-shot diagnostic: can the camera actually SEE the beam spot?

This is the go/no-go test for closed-loop alignment (spot_align_fire.py).
That whole approach rests on one assumption -- that the beam's impact point
falls inside the camera's field of view -- and as of 2026-08-11 that is in
doubt: the camera is mounted on the top-rear of the laser module looking
lengthwise down the body, so the barrel/heatsink occludes roughly the
bottom two-thirds of the frame and the ground is only visible in a strip
along the top. The impact point sits right at that occlusion boundary.

Rather than theorise, this fires ONE short pulse and saves the evidence:
  baseline.jpg  - scene with the laser off
  lit.jpg       - same scene during the pulse
  diff.jpg      - the difference, which is where the spot shows up
and reports the peak difference and the spot's pixel location.

No alignment, no correction, no full-power shot -- one pulse, three images.

SAFETY: this is a real full-power emission (the driver has no power
control), so it will mark whatever it is pointed at. Keep it short, point
it somewhere you don't mind marking, and confirm the area is clear first.
"""
import argparse
import logging
import threading
import time

import cv2

import sys
from pathlib import Path

_RIG_DIR = Path(__file__).resolve().parent.parent
if str(_RIG_DIR) not in sys.path:
    sys.path.insert(0, str(_RIG_DIR))

from detect_and_aim import aim, clamp, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX
from fire_control import FireController
from spot_align_fire import _open_camera, detect_spot_px, SPOT_PULSE_S, CAPTURE_DELAY_S

log = logging.getLogger("spot_probe")

# No camera in the decision loop here, so there is no real detection
# confidence to gate on. This is an explicit manual override, same posture
# as char_test.py: the operator is the gate, not the model.
MANUAL_OVERRIDE_CONFIDENCE = 1.0


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--pan", type=float, required=True)
    p.add_argument("--tilt", type=float, required=True)
    p.add_argument("--pulse", type=float, default=SPOT_PULSE_S)
    p.add_argument("--outdir", default="/tmp")
    p.add_argument("--exposure", type=int, default=None,
                   help="Force exposure in microseconds. In daylight, deliberately "
                        "under-exposing (e.g. 500-2000) crushes the scene toward black "
                        "while the laser spot still saturates. Omit for auto.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    pan = clamp(args.pan, PAN_MIN, PAN_MAX)
    tilt = clamp(args.tilt, TILT_MIN, TILT_MAX)
    log.info("aiming pan=%.1f tilt=%.1f", pan, tilt)
    aim(pan, tilt)
    time.sleep(2.0)

    picam2 = _open_camera(exposure_us=args.exposure)
    controller = FireController(dry_run=args.dry_run)
    try:
        baseline = picam2.capture_array()
        cv2.imwrite(f"{args.outdir}/baseline.jpg", baseline)

        grabbed = {}

        def _grab():
            time.sleep(CAPTURE_DELAY_S)
            grabbed["frame"] = picam2.capture_array()

        t = threading.Thread(target=_grab)
        t.start()
        try:
            controller.arm()
            controller.begin_aim()
            fired = controller.trigger(MANUAL_OVERRIDE_CONFIDENCE, dwell_s=args.pulse)
        finally:
            t.join()

        lit = grabbed.get("frame")
        if lit is None:
            log.info("no frame captured during pulse")
            return
        cv2.imwrite(f"{args.outdir}/lit.jpg", lit)
        log.info("pulse fired=%s, frames saved", fired)

        a = cv2.cvtColor(baseline, cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(lit, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(b, a)
        cv2.imwrite(f"{args.outdir}/diff.jpg", diff)
        log.info("peak grayscale frame-difference: %.1f (0-255)", float(diff.max()))

        # 450nm lands overwhelmingly in the blue channel, so a signed
        # blue-minus-baseline difference discriminates the spot from
        # general scene/exposure drift far better than grayscale, which
        # dilutes it across three channels. Reported separately so a weak
        # grayscale result doesn't mask a clear blue one.
        import numpy as np
        blue = lit[:, :, 0].astype(np.int16) - baseline[:, :, 0].astype(np.int16)
        blue_pos = np.clip(blue, 0, 255).astype(np.uint8)
        cv2.imwrite(f"{args.outdir}/diff_blue.jpg", blue_pos)
        by, bx = np.unravel_index(int(blue_pos.argmax()), blue_pos.shape)
        log.info("peak BLUE-channel increase: %d at (%d, %d); pixels >25: %d",
                 int(blue_pos.max()), bx, by, int((blue_pos > 25).sum()))

        spot = detect_spot_px(baseline, lit)
        if spot is None:
            log.info("RESULT: spot NOT detected -- closed-loop alignment is not viable "
                     "with the camera in its current position")
        else:
            h, w = baseline.shape[:2]
            log.info("RESULT: spot detected at (%.0f, %.0f) in a %dx%d frame -- "
                     "closed-loop alignment is viable", spot[0], spot[1], w, h)
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of spot probe")
        controller.close()
        picam2.stop()


if __name__ == "__main__":
    main()
