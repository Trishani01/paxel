"""
Filmed demo: scanning sweeps, then engage each recorded target in turn.

Uses the operator-verified positions in targets.json rather than live
detection. That is a deliberate choice for the demo: those coordinates were
confirmed by eye against the actual weeds, so this run does not depend on the
crown detector, the pilot beam, or any calibration -- all of which were still
being worked out. It shows the machine doing the thing; the autonomy layer
gets reconnected once the marker can be seen at firing tilt.

Sequence:
  1. SCAN   two slow sweeps across the pan range, so the camera reads as
            searching rather than jumping. Nothing fires.
  2. ENGAGE for each target: move, let the servos settle, fire.

Every shot goes through FireController -- arm, gate, watchdog, and the
pin-low guarantee on every exit path.

NOTE the servos have no position feedback, so these are commanded angles and
the script cannot verify the arm actually arrived. It only holds while the
rig and weeds stay exactly where they were when the targets were recorded.
"""
import argparse
import json
import logging
import time

from detect_and_aim import aim, clamp, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX, SERVO_SETTLE_S
from fire_control import FireController

log = logging.getLogger("demo_run")

import os
TARGETS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "targets.json")
MANUAL_OVERRIDE_CONFIDENCE = 1.0   # positions are operator-verified, not model-detected

SCAN_FROM, SCAN_TO = 10.0, 150.0
SCAN_TILT = 130.0   # scan higher than the firing tilts: a flatter attitude
                    # sweeps a wider arc of ground and keeps the emitter clear
                    # of the targets while searching
SCAN_STEP = 10.0
SCAN_PAUSE_S = 0.45                # slow enough to read as deliberate on film


def scan_sweeps(loops):
    """Sweep the pan range and back, `loops` times. Nothing fires."""
    for loop in range(1, loops + 1):
        log.info("scan loop %d/%d", loop, loops)
        pans = [SCAN_FROM + i * SCAN_STEP
                for i in range(int((SCAN_TO - SCAN_FROM) / SCAN_STEP) + 1)]
        for pan in pans + pans[::-1]:
            aim(clamp(pan, PAN_MIN, PAN_MAX), clamp(SCAN_TILT, TILT_MIN, TILT_MAX))
            time.sleep(SCAN_PAUSE_S)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--dwell", type=float, default=15.0,
                   help="Seconds per target. 15s on a well-centred crown does the "
                        "job; 40s was compensating for hitting leaves rather than "
                        "the centre, and quadruples lens fouling during a run.")
    p.add_argument("--loops", type=int, default=2)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    with open(TARGETS_PATH) as f:
        targets = sorted(json.load(f)["targets"], key=lambda t: t["id"])
    log.info("%d target(s) loaded, %.0fs dwell each -> %.0fs total emission",
             len(targets), args.dwell, len(targets) * args.dwell)

    scan_sweeps(args.loops)
    log.info("scan complete -- engaging")

    controller = FireController(dry_run=args.dry_run)
    try:
        for t in targets:
            pan = clamp(float(t["pan"]), PAN_MIN, PAN_MAX)
            tilt = clamp(float(t["tilt"]), TILT_MIN, TILT_MAX)
            log.info("--- TARGET %d: pan=%.1f tilt=%.1f ---", t["id"], pan, tilt)
            aim(pan, tilt)
            time.sleep(SERVO_SETTLE_S)
            controller.arm()
            controller.begin_aim()
            fired = controller.trigger(MANUAL_OVERRIDE_CONFIDENCE, dwell_s=args.dwell)
            log.info("TARGET %d: %s", t["id"], "FIRED" if fired else "gate failed")
            if not fired:
                return
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of demo run")
        controller.close()
    log.info("demo complete")


if __name__ == "__main__":
    main()
