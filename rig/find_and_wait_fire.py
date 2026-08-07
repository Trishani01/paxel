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


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--dwell", type=float, default=MAX_DWELL_S)
    p.add_argument("--start-pan", type=float, default=PAN_CENTER)
    p.add_argument("--start-tilt", type=float, default=TILT_CENTER)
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
                log.info("shot fired" if fired else "gate failed at fire time")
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
