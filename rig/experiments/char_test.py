"""
Manual char/damage test: fixed-dwell single shot, no camera, no detection.

Used for the standoff-distance ladder (5cm/2cm/1cm/mm) to find the closest
distance at which a defocused beam chars plant tissue -- see docs/HARDWARE_NOTES.md.
Also used for direct fixed-angle aim calibration (--pan/--tilt): commands
an exact known servo angle with no camera/model in the loop at all, so the
operator can measure pure aim-math accuracy (commanded angle vs where the
beam actually lands) without any YOLO bounding-box noise mixed in.

There is no camera in this loop, so there is no real confidence to gate on.
FIRE_CONF_GATE is satisfied with a fixed 1.0 -- an explicit manual override,
not a claim that a target was detected. The operator is the gate: nothing
fires until you confirm the target is placed and you're clear.
"""
import argparse
import logging
import sys
import time

from pathlib import Path

_RIG_DIR = Path(__file__).resolve().parent.parent
if str(_RIG_DIR) not in sys.path:
    sys.path.insert(0, str(_RIG_DIR))

from fire_control import FireController

log = logging.getLogger("char_test")

MANUAL_OVERRIDE_CONFIDENCE = 1.0
AIM_SETTLE_S = 3.0   # only used with --pan/--tilt, before the confirm prompt


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    p = argparse.ArgumentParser()
    p.add_argument("--dwell", type=float, required=True, help="Dwell time in seconds for this shot.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--standoff", type=str, default="", help="Label only, e.g. '2cm' -- logged for the record.")
    p.add_argument("--pan", type=float, default=None,
                    help="Command this exact pan angle directly, no camera/detection involved. "
                         "Requires --tilt too.")
    p.add_argument("--tilt", type=float, default=None,
                    help="Command this exact tilt angle directly, no camera/detection involved. "
                         "Requires --pan too.")
    args = p.parse_args()

    if (args.pan is None) != (args.tilt is None):
        sys.exit("--pan and --tilt must be given together.")

    if args.pan is not None:
        from detect_and_aim import aim, clamp, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX
        pan = clamp(args.pan, PAN_MIN, PAN_MAX)
        tilt = clamp(args.tilt, TILT_MIN, TILT_MAX)
        log.info("commanding fixed angle pan=%.1f tilt=%.1f (no camera/detection)", pan, tilt)
        aim(pan, tilt)
        time.sleep(AIM_SETTLE_S)

    controller = FireController(dry_run=args.dry_run)
    try:
        controller.arm()
        controller.begin_aim()  # no servo move here -- aim already happened above (or module is clamped)

        label = f" at standoff={args.standoff}" if args.standoff else ""
        input(f"Target placed{label}, dwell={args.dwell}s. Confirm clear and ready, press Enter to fire "
              f"(Ctrl-C to abort): ")

        fired = controller.trigger(MANUAL_OVERRIDE_CONFIDENCE, dwell_s=args.dwell)
        log.info("shot fired" if fired else "shot did not fire (unexpected -- override confidence should always pass gate)")
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of char test")
        controller.close()


if __name__ == "__main__":
    main()
