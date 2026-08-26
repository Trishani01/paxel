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

# Rescaled for the 270-degree pan scale (2026-08-26): 15-225 covers roughly the
# same physical arc that 10-150 did under the old 180 scale.
SCAN_FROM, SCAN_TO = 15.0, 225.0
SCAN_TILT = 130.0   # scan higher than the firing tilts: a flatter attitude
                    # sweeps a wider arc of ground and keeps the emitter clear
                    # of the targets while searching
SCAN_STEP = 10.0
SCAN_PAUSE_S = 0.45                # slow enough to read as deliberate on film


def scan_sweeps(seconds):
    """Sweep pan back and forth for roughly `seconds`, then stop. Nothing fires.

    Time-bounded rather than counted in loops so the on-camera search reads as a
    fixed beat regardless of how wide the pan range happens to be."""
    pans = [SCAN_FROM + i * SCAN_STEP
            for i in range(int((SCAN_TO - SCAN_FROM) / SCAN_STEP) + 1)]
    sweep = pans + pans[::-1]
    log.info("scanning for ~%.0fs", seconds)
    deadline = time.monotonic() + seconds
    i = 0
    while time.monotonic() < deadline:
        pan = sweep[i % len(sweep)]
        aim(clamp(pan, PAN_MIN, PAN_MAX), clamp(SCAN_TILT, TILT_MIN, TILT_MAX))
        time.sleep(SCAN_PAUSE_S)
        i += 1


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--dwell", type=float, default=15.0,
                   help="Seconds per target. 15s on a well-centred crown does the "
                        "job; 40s was compensating for hitting leaves rather than "
                        "the centre, and quadruples lens fouling during a run.")
    p.add_argument("--scan-seconds", type=float, default=10.0,
                   help="How long to sweep before engaging.")
    p.add_argument("--lift-tilt", type=float, default=130.0,
                   help="Tilt to raise to when travelling between targets, so the "
                        "emitter rides clear of the plants rather than dragging "
                        "through them.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    with open(TARGETS_PATH) as f:
        targets = sorted(json.load(f)["targets"], key=lambda t: t["id"])
    log.info("%d target(s) loaded, %.0fs dwell each -> %.0fs total emission",
             len(targets), args.dwell, len(targets) * args.dwell)

    scan_sweeps(args.scan_seconds)
    log.info("scan complete -- engaging")

    controller = FireController(dry_run=args.dry_run)
    try:
        for t in targets:
            pan = clamp(float(t["pan"]), PAN_MIN, PAN_MAX)
            tilt = clamp(float(t["tilt"]), TILT_MIN, TILT_MAX)
            log.info("--- TARGET %d: pan=%.1f tilt=%.1f ---", t["id"], pan, tilt)
            # Travel with the nozzle lifted, then drop onto the target. Keeps the
            # emitter clear of foliage in transit instead of sweeping through it.
            lift = clamp(args.lift_tilt, TILT_MIN, TILT_MAX)
            aim(pan, lift)
            time.sleep(1.2)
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
