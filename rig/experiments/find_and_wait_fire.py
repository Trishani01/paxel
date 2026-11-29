"""
Live-target test with an explicit human fire gate: scan for ALL targets in
range, settle+re-check each candidate (same discipline as run_one_shot()),
then WAIT for a single external fire signal that authorizes firing at every
one of them in turn -- "aimed" and "fire" are two distinct, separately-
confirmed steps here instead of one atomic call per shot.

Signal is a touched file, not stdin, since this is driven over SSH from a
non-interactive caller: touch FIRE_SIGNAL to fire, touch ABORT_SIGNAL to
abort before firing starts. Whichever appears first wins. Times out and
aborts safely if neither appears within WAIT_TIMEOUT_S. Once firing starts
there's no further gate between targets -- one go-ahead covers the whole
list, per operator instruction 2026-08-07 ("shoot at all of them").
"""
import argparse
import logging
import os
import time

import sys
from pathlib import Path

_RIG_DIR = Path(__file__).resolve().parent.parent
if str(_RIG_DIR) not in sys.path:
    sys.path.insert(0, str(_RIG_DIR))

from detect_and_aim import find_targets, aim, best_detection, nozzle_fire_angle, SERVO_SETTLE_S, PAN_CENTER, TILT_CENTER
from fire_control import FireController, MAX_DWELL_S

log = logging.getLogger("find_and_wait_fire")

FIRE_SIGNAL = "/tmp/fire_now"
ABORT_SIGNAL = "/tmp/fire_abort"
WAIT_TIMEOUT_S = 120.0

# Pattern-fire: after each target's gated shot fires, nudge pan by a small
# step and fire again, twice more -- operator-requested 2026-08-07 to cover
# a small area around each identified target instead of a single point.
# Each step is in SERVO DEGREES, not mm: no reliable standoff distance was
# available to convert mm to degrees, so these are a conservative first
# guess (~2mm and ~-22mm respectively at a rough assumed 30cm standoff,
# direction assumed NOT verified) -- calibrate PATTERN_STEP2_DEG/
# PATTERN_STEP3_DEG from the real-world mark spacing this run produces
# before trusting the numbers. Steps are relative to the PREVIOUS shot's
# position (cumulative), matching "fire, move 2mm right, fire, move 22mm
# left, fire".
PATTERN_STEP2_DEG = 0.4
PATTERN_STEP3_DEG = -4.2


def _settle_and_refine(pan, tilt):
    """ONE settle+re-check pass at (pan, tilt), converging the CAMERA on
    the target -- NOT the nozzle-fire angle yet. Returns (conf, camera_pan,
    camera_tilt) or None if the target is lost. Caller must run the result
    through nozzle_fire_angle() before aim()-ing there to actually fire.

    Simplified from two passes to one 2026-08-07: the second pass was
    losing the target far more often than the first even when the first
    found it well-centered -- real detection noise (night lighting/flash),
    not an aiming problem, so a second check was mostly just costing shots
    rather than adding precision."""
    aim(pan, tilt)
    time.sleep(SERVO_SETTLE_S)

    check = best_detection(near_center=True, ref_pan=pan, ref_tilt=tilt)
    if check is None:
        return None
    conf, fresh_pan, fresh_tilt = check
    return conf, fresh_pan, fresh_tilt


def _pattern_fire_remaining(controller, last_pan, last_tilt, dwell):
    """Shots 2 and 3 of one target's pattern: move by a step, settle, fresh
    confidence check at the new position, fire if it still passes -- same
    settle+re-check discipline as the first shot, just no wait-for-signal
    gate (the operator already gave the go-ahead for the whole run)."""
    pan = last_pan
    for i, step in enumerate((PATTERN_STEP2_DEG, PATTERN_STEP3_DEG), start=2):
        pan = pan + step
        aim(pan, last_tilt)
        time.sleep(SERVO_SETTLE_S)

        check = best_detection(near_center=True, ref_pan=pan, ref_tilt=last_tilt)
        if check is None:
            log.info("pattern shot %d/3: no detection at pan=%.1f, stopping pattern", i, pan)
            return
        conf, _, _ = check

        controller.arm()
        controller.begin_aim()
        fired = controller.trigger(conf, dwell_s=dwell)
        log.info("pattern shot %d/3 at pan=%.1f (step=%.1fdeg): %s",
                  i, pan, step, "fired" if fired else "gate failed")
        if not fired:
            return


def _fire_all_targets(controller, targets, dwell, pattern):
    """Fires at each candidate in turn. Each target gets its own fresh
    settle+re-check immediately before its shot (targets found earlier in
    the scan may be stale by the time we get to them) -- a target lost by
    the time its turn comes just gets skipped, not treated as a fault."""
    for i, (_, pan, tilt) in enumerate(targets, start=1):
        controller.arm()
        controller.begin_aim()
        refined = _settle_and_refine(pan, tilt)
        if refined is None:
            controller.abort_aim(f"target {i}/{len(targets)} lost before firing")
            log.info("target %d/%d: lost before firing, skipping", i, len(targets))
            continue
        final_conf, camera_pan, camera_tilt = refined

        nozzle_pan, nozzle_tilt = nozzle_fire_angle(camera_pan, camera_tilt)
        aim(nozzle_pan, nozzle_tilt)
        time.sleep(SERVO_SETTLE_S)

        fired = controller.trigger(final_conf, dwell_s=dwell)
        log.info("target %d/%d: camera converged at pan=%.1f tilt=%.1f, fired at nozzle pan=%.1f tilt=%.1f: %s",
                  i, len(targets), camera_pan, camera_tilt, nozzle_pan, nozzle_tilt,
                  "fired" if fired else "gate failed")
        if fired and pattern:
            _pattern_fire_remaining(controller, nozzle_pan, nozzle_tilt, dwell)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--dwell", type=float, default=MAX_DWELL_S)
    p.add_argument("--start-pan", type=float, default=PAN_CENTER)
    p.add_argument("--start-tilt", type=float, default=TILT_CENTER)
    p.add_argument("--pattern", action="store_true",
                    help="After each target's gated shot, fire twice more at pan offsets "
                         "PATTERN_STEP2_DEG and PATTERN_STEP3_DEG (cumulative) from it.")
    p.add_argument("--single", action="store_true",
                    help="Fire only the single highest-confidence target found, ignore the rest "
                         "-- for focused calibration shots instead of area coverage.")
    p.add_argument("--no-scan", action="store_true",
                    help="Skip the pan sweep entirely -- just check start-pan/start-tilt. For "
                         "when the target is known to be right there already.")
    args = p.parse_args()

    for f in (FIRE_SIGNAL, ABORT_SIGNAL):
        if os.path.exists(f):
            os.remove(f)

    targets = find_targets(args.start_pan, args.start_tilt, wide_scan=not args.no_scan)
    if not targets:
        log.info("no detection anywhere in scan, nothing to arm for")
        return

    if args.single:
        best = max(targets, key=lambda t: t[0])
        log.info("--single: keeping only the highest-confidence target (conf=%.2f), dropping %d other(s)",
                  best[0], len(targets) - 1)
        targets = [best]

    log.info("FOUND %d target(s) -- waiting up to %.0fs for fire signal (%s) or abort (%s)",
              len(targets), WAIT_TIMEOUT_S, FIRE_SIGNAL, ABORT_SIGNAL)
    for i, (conf, pan, tilt) in enumerate(targets, start=1):
        log.info("  target %d: conf=%.2f pan=%.1f tilt=%.1f", i, conf, pan, tilt)

    controller = FireController()
    try:
        waited = 0.0
        while waited < WAIT_TIMEOUT_S:
            if os.path.exists(ABORT_SIGNAL):
                os.remove(ABORT_SIGNAL)
                log.info("aborted by signal before firing")
                return
            if os.path.exists(FIRE_SIGNAL):
                os.remove(FIRE_SIGNAL)
                _fire_all_targets(controller, targets, args.dwell, args.pattern)
                return
            time.sleep(0.2)
            waited += 0.2

        log.info("timed out waiting for fire signal (%.0fs), nothing fired", WAIT_TIMEOUT_S)
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of test")
        controller.close()


if __name__ == "__main__":
    main()
