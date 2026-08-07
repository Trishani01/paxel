"""
Live-target test with an explicit human fire gate: find the target, settle,
fresh re-check (same as run_one_shot()), then WAIT for an external fire
signal instead of triggering immediately. Lets one operator watch the aim
result and a second (or the same, over a separate channel) decide when to
actually fire -- "aimed" and "fire" are two distinct, separately-confirmed
steps here instead of one atomic call.

Signal is a touched file, not stdin, since this is driven over SSH from a
non-interactive caller: touch FIRE_SIGNAL to fire, touch ABORT_SIGNAL to
abort. Whichever appears first wins. Times out and aborts safely if
neither appears within WAIT_TIMEOUT_S.
"""
import argparse
import logging
import os
import time

from detect_and_aim import find_target, aim, best_detection, SERVO_SETTLE_S, PAN_CENTER, TILT_CENTER
from fire_control import FireController, MAX_DWELL_S

log = logging.getLogger("find_and_wait_fire")

FIRE_SIGNAL = "/tmp/fire_now"
ABORT_SIGNAL = "/tmp/fire_abort"
WAIT_TIMEOUT_S = 120.0

# Pattern-fire: after the gated shot fires, nudge pan by a small step and
# fire again, twice more -- operator-requested 2026-08-07 to cover a small
# area around the identified target instead of a single point. Each step is
# in SERVO DEGREES, not mm: no reliable standoff distance was available to
# convert mm to degrees, so these are a conservative first guess (~2mm and
# ~-22mm respectively at a rough assumed 30cm standoff, direction assumed
# NOT verified) -- calibrate PATTERN_STEP2_DEG/PATTERN_STEP3_DEG from the
# real-world mark spacing this run produces before trusting the numbers.
# Steps are relative to the PREVIOUS shot's position (cumulative), matching
# "fire, move 2mm right, fire, move 22mm left, fire".
PATTERN_STEP2_DEG = 0.4
PATTERN_STEP3_DEG = -4.2


def _pattern_fire_remaining(controller, last_pan, last_tilt, dwell):
    """Shots 2 and 3 of the pattern: move by a step, settle, fresh
    confidence check at the new position, fire if it still passes -- same
    settle+re-check discipline as the first shot, just no wait-for-signal
    gate (the operator already gave the go-ahead for the whole pattern)."""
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


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--dwell", type=float, default=MAX_DWELL_S)
    p.add_argument("--start-pan", type=float, default=PAN_CENTER)
    p.add_argument("--start-tilt", type=float, default=TILT_CENTER)
    p.add_argument("--pattern", action="store_true",
                    help="After the gated shot, fire twice more at pan offsets PATTERN_STEP2_DEG "
                         "and PATTERN_STEP3_DEG (cumulative) from it.")
    args = p.parse_args()

    for f in (FIRE_SIGNAL, ABORT_SIGNAL):
        if os.path.exists(f):
            os.remove(f)

    detection = find_target(args.start_pan, args.start_tilt)
    if detection is None:
        log.info("no detection anywhere in scan, nothing to arm for")
        return
    _, pan, tilt = detection

    controller = FireController()
    try:
        controller.arm()
        controller.begin_aim()
        aim(pan, tilt)
        time.sleep(SERVO_SETTLE_S)

        recheck = best_detection(near_center=True, ref_pan=pan, ref_tilt=tilt)
        if recheck is None:
            controller.abort_aim("no detection on fresh re-check")
            log.info("target lost on fresh re-check, aborted")
            return
        _, fresh_pan, fresh_tilt = recheck

        aim(fresh_pan, fresh_tilt)
        time.sleep(SERVO_SETTLE_S)

        final = best_detection(near_center=True, ref_pan=fresh_pan, ref_tilt=fresh_tilt)
        if final is None:
            controller.abort_aim("no detection on final re-check")
            log.info("target lost on final re-check, aborted")
            return
        final_conf, _, _ = final
        log.info("AIMED pan=%.1f tilt=%.1f conf=%.2f -- waiting up to %.0fs for fire signal (%s) or abort (%s)",
                  fresh_pan, fresh_tilt, final_conf, WAIT_TIMEOUT_S, FIRE_SIGNAL, ABORT_SIGNAL)

        waited = 0.0
        while waited < WAIT_TIMEOUT_S:
            if os.path.exists(ABORT_SIGNAL):
                os.remove(ABORT_SIGNAL)
                controller.abort_aim("external abort signal")
                log.info("aborted by signal")
                return
            if os.path.exists(FIRE_SIGNAL):
                os.remove(FIRE_SIGNAL)
                fired = controller.trigger(final_conf, dwell_s=args.dwell)
                shot_label = "1/3" if args.pattern else "1/1"
                if fired:
                    log.info("shot %s fired", shot_label)
                else:
                    log.info("gate failed at fire time")
                if fired and args.pattern:
                    _pattern_fire_remaining(controller, fresh_pan, fresh_tilt, args.dwell)
                return
            time.sleep(0.2)
            waited += 0.2

        controller.abort_aim("fire signal timeout")
        log.info("timed out waiting for fire signal (%.0fs), aborted", WAIT_TIMEOUT_S)
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of test")
        controller.close()


if __name__ == "__main__":
    main()
