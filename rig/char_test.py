"""
Manual char/damage test: fixed-dwell single shot, no camera, no servo move.

Used for the standoff-distance ladder (5cm/2cm/1cm/mm) to find the closest
distance at which a defocused beam chars plant tissue -- see CLAUDE.md.
Module is clamped and manually positioned at a measured standoff; this
script only handles the arm/fire state machine and dwell timing, nothing
about aiming.

There is no camera in this loop, so there is no real confidence to gate on.
FIRE_CONF_GATE is satisfied with a fixed 1.0 -- an explicit manual override,
not a claim that a target was detected. The operator is the gate: nothing
fires until you confirm the target is placed and you're clear.
"""
import argparse
import logging
import sys

from fire_control import FireController

log = logging.getLogger("char_test")

MANUAL_OVERRIDE_CONFIDENCE = 1.0


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    p = argparse.ArgumentParser()
    p.add_argument("--dwell", type=float, required=True, help="Dwell time in seconds for this shot.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--standoff", type=str, default="", help="Label only, e.g. '2cm' -- logged for the record.")
    args = p.parse_args()

    controller = FireController(dry_run=args.dry_run)
    try:
        controller.arm()
        controller.begin_aim()  # no servo move -- module is clamped, this just satisfies the state machine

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
