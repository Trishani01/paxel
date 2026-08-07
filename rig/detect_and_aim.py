from adafruit_servokit import ServoKit
from ultralytics import YOLO
import subprocess, time, argparse, logging, sys, math
import cv2

from fire_control import FireController, FireFault, FIRE_CONF_GATE, SERVO_SETTLE_S, MAX_DWELL_S

log = logging.getLogger("detect_and_aim")

# --- config ---
MODEL = "../weights/best.pt"   # fixed 2026-07-31: stale path from pre-merge ~/orchard layout
FRAME = "/home/pi/orchard/frame.jpg"
MODEL_CONF = 0.25    # YOLO inference threshold -- distinct from FIRE_CONF_GATE
                      # (fire_control.py), which is re-checked again at fire time
LOW_BIAS = 0.8        # aim toward crown, not box center

# Fire-time re-check must be validated by a detection of the SAME target,
# not just any confident box anywhere in the new frame. After aim() moves
# the servos, the camera is now pointed at where the target should be, so
# a genuine re-detection of it should land near frame center -- a confident
# box far from center at that point is a different object (bug found live
# 2026-08-04: re-check picked up a recurring edge-of-frame detection and
# fired on its confidence while aiming at the original, unrelated box).
RECHECK_CENTER_TOLERANCE_FRAC = 0.35   # fraction of min(w,h) from center

PAN, TILT = 1, 0   # inverted 2026-07-30: 25kg tilt servo is on channel 0, pan on channel 1
PAN_MIN, PAN_MAX = 5, 175
TILT_MIN, TILT_MAX = 115, 160   # HARD LIMIT confirmed 2026-07-31: never pass
                                  # under 115. 125 = level. Range above 125 UNTESTED.
                                  # Narrow on purpose -- widen only after more
                                  # of the range is mapped the same cautious way.
PAN_CENTER, TILT_CENTER = 90, 145   # TILT_CENTER=145: search-from-level default
                                     # for normal range. 125 is the spirit-level
                                     # "level" reference (still true), but at this
                                     # ~4cm close-range bench standoff 125 frames
                                     # the target poorly (conf ~0.28) vs 145 (conf
                                     # 0.65) -- 145 is the practical search default.
                                     # 90 (straight down) and 45 (hit the mounting
                                     # plate) remain confirmed unsafe.
HFOV, VFOV = 16.4, 9.2

# Search scan: if center doesn't find anything, sweep pan right then left at
# the SAME tilt before giving up -- changed 2026-08-07 from a full pan+tilt
# grid to pan-only, since the operator sets start_tilt to the height the
# target should already be at; only the horizontal position needs searching.
# If that whole pan sweep finds nothing, drop tilt by SCAN_TILT_DROP_DEG and
# repeat the same pan sweep once before giving up entirely (also 2026-08-07,
# night testing -- start_tilt alone doesn't always land in view).
# Coarse settle only (SCAN_SETTLE_S) -- these positions are for FINDING a
# candidate, not firing. Whatever position the scan lands on still goes
# through the full SERVO_SETTLE_S + fresh re-check + gate before any fire.
SCAN_PAN_RIGHT_DEG = 59   # PAN_CENTER + this, scanned first
SCAN_PAN_LEFT_DEG = 50    # PAN_CENTER - this, scanned second
SCAN_PAN_STEP_DEG = 10
SCAN_TILT_DROP_DEG = 10   # single fallback tilt, clamped to TILT_MIN
SCAN_SETTLE_S = 1.0

# Camera-nozzle parallax (tilt plane only, no pan offset): camera sits
# 1.5cm behind the nozzle along the tilt swing, 11cm behind it along the
# beam axis. Correction = atan(perpendicular_offset / camera_to_target),
# camera_to_target = standoff + along-axis offset. Valid at ~5cm standoff;
# re-derive if standoff changes. Sign unverified -- confirm empirically
# (predicted vs actual burn mark) before trusting at full power.
STANDOFF_CM = 5.0
CAM_ALONG_AXIS_CM = 11.0
CAM_PERPENDICULAR_CM = 1.5
TILT_PARALLAX_DEG = math.degrees(math.atan(CAM_PERPENDICULAR_CM / (STANDOFF_CM + CAM_ALONG_AXIS_CM)))

# Empirical trim on top of the physics-model parallax above, from live
# fire-and-measure iteration -- NOT derived, measured. 2026-08-07: after the
# ref_pan/ref_tilt fix, a shot landed ~0.5cm high of leaf center; operator
# call was "lower slightly". Small negative nudge, refine further from the
# next shot's measured offset rather than assuming this is dialed in.
TILT_EMPIRICAL_TRIM_DEG = -0.5

kit = ServoKit(channels=16)
model = YOLO(MODEL)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def capture():
    subprocess.run([
        "rpicam-jpeg", "-o", FRAME, "-t", "1500", "--width", "1280", "--height", "720", "-n"
    ], check=True, capture_output=True)
    return cv2.imread(FRAME)


def pixel_to_angles(x, y, w, h, ref_pan=PAN_CENTER, ref_tilt=TILT_CENTER):
    """Converts a pixel offset to an absolute pan/tilt. ref_pan/ref_tilt is
    where the camera actually was pointed when the frame was captured --
    NOT necessarily PAN_CENTER/TILT_CENTER. Bug found live 2026-08-07: this
    used to hardcode PAN_CENTER/TILT_CENTER as the reference regardless of
    the camera's real position, so every scan-grid hit (and every
    --start-tilt search, and every fire-time re-check after the servo had
    already moved) computed a wrong absolute angle -- off by exactly however
    far the real camera position was from PAN_CENTER/TILT_CENTER."""
    pan  = ref_pan  - ((x - w/2) / w) * HFOV
    tilt = ref_tilt - ((y - h/2) / h) * VFOV + TILT_PARALLAX_DEG + TILT_EMPIRICAL_TRIM_DEG
    return clamp(pan, PAN_MIN, PAN_MAX), clamp(tilt, TILT_MIN, TILT_MAX)


def best_detection(near_center=False, ref_pan=PAN_CENTER, ref_tilt=TILT_CENTER):
    """Fresh capture + inference, every call. Returns (conf, pan, tilt) for
    the highest-confidence qualifying box, or None if nothing qualifies.
    Never reuses a previous frame.

    ref_pan/ref_tilt MUST be the pan/tilt the camera is actually sitting at
    right now (i.e. whatever the last aim() call used) -- see
    pixel_to_angles(). Defaults to PAN_CENTER/TILT_CENTER only because
    that's correct for the very first call before any aim() has happened.

    near_center=False (default): highest-confidence box anywhere, clearing
    MODEL_CONF. Used for the initial search (find_target()), where the
    target's position in frame is unknown.

    near_center=True: only considers boxes whose center falls within
    RECHECK_CENTER_TOLERANCE_FRAC of frame center, highest-confidence among
    those, or None if none qualify. Used for the fire-time re-check --
    after aim() has already pointed the camera at the target, a genuine
    re-detection of it should be near center; a confident box elsewhere in
    frame is a different object and must not be allowed to validate firing
    at the original aim point."""
    img = capture()
    h, w = img.shape[:2]
    results = model(img, imgsz=640, conf=MODEL_CONF, verbose=False)
    boxes = results[0].boxes
    if len(boxes) == 0:
        return None

    candidates = boxes
    if near_center:
        cx, cy = w / 2, h / 2
        max_dist = RECHECK_CENTER_TOLERANCE_FRAC * min(w, h)

        def near(b):
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            bx, by = (x1 + x2) / 2, (y1 + y2) / 2
            return ((bx - cx) ** 2 + (by - cy) ** 2) ** 0.5 <= max_dist

        candidates = [b for b in boxes if near(b)]
        if not candidates:
            log.info("re-check: %d box(es) in frame but none within center tolerance", len(boxes))
            return None

    best = max(candidates, key=lambda b: float(b.conf[0]))
    x1, y1, x2, y2 = [float(v) for v in best.xyxy[0]]
    conf = float(best.conf[0])

    target_x = (x1 + x2) / 2
    target_y = y1 + LOW_BIAS * (y2 - y1)
    pan, tilt = pixel_to_angles(target_x, target_y, w, h, ref_pan, ref_tilt)
    log.info("detection conf=%.2f box=(%.0f,%.0f)-(%.0f,%.0f) ref=(%.1f,%.1f) -> pan=%.1f tilt=%.1f",
              conf, x1, y1, x2, y2, ref_pan, ref_tilt, pan, tilt)
    return conf, pan, tilt


def aim(pan, tilt):
    kit.servo[PAN].angle = pan
    kit.servo[TILT].angle = tilt


def _scan_pan_at_tilt(center_pan, tilt):
    """Sweep right (center_pan + SCAN_PAN_RIGHT_DEG) first, then left
    (center_pan - SCAN_PAN_LEFT_DEG), at a fixed tilt. Returns a detection
    or None."""
    right_stop = clamp(center_pan + SCAN_PAN_RIGHT_DEG, PAN_MIN, PAN_MAX)
    left_stop = clamp(center_pan - SCAN_PAN_LEFT_DEG, PAN_MIN, PAN_MAX)
    pans = list(range(int(center_pan), int(right_stop) + 1, SCAN_PAN_STEP_DEG)) + \
           list(range(int(center_pan), int(left_stop) - 1, -SCAN_PAN_STEP_DEG))
    for pan in pans:
        aim(pan, tilt)
        time.sleep(SCAN_SETTLE_S)
        detection = best_detection(ref_pan=pan, ref_tilt=tilt)
        if detection is not None:
            log.info("scan hit at pan=%d tilt=%.1f", pan, tilt)
            return detection
    return None


def find_target(start_pan=PAN_CENTER, start_tilt=TILT_CENTER):
    """
    Try (start_pan, start_tilt) first (fast path). If nothing clears
    MODEL_CONF there, sweep pan right then left at the SAME start_tilt. If
    that whole sweep finds nothing, drop tilt by SCAN_TILT_DROP_DEG and
    repeat the same pan sweep once more before giving up. Coarse settle
    only (SCAN_SETTLE_S) throughout -- this is a search for a candidate,
    not a fire position, so it's NOT held to the same safety standard as
    SERVO_SETTLE_S. Whatever position finds a target still goes through the
    full settle+re-check+gate before firing.
    """
    start_tilt = clamp(start_tilt, TILT_MIN, TILT_MAX)
    aim(start_pan, start_tilt)
    time.sleep(SCAN_SETTLE_S)
    detection = best_detection(ref_pan=start_pan, ref_tilt=start_tilt)
    if detection is not None:
        return detection

    log.info("no detection at center, scanning pan right then left at tilt=%.1f", start_tilt)
    detection = _scan_pan_at_tilt(start_pan, start_tilt)
    if detection is not None:
        return detection

    dropped_tilt = clamp(start_tilt - SCAN_TILT_DROP_DEG, TILT_MIN, TILT_MAX)
    log.info("no detection in pan sweep, dropping tilt to %.1f and re-scanning", dropped_tilt)
    return _scan_pan_at_tilt(start_pan, dropped_tilt)


def run_one_shot(controller, start_pan=PAN_CENTER, start_tilt=TILT_CENTER):
    """
    Single-shot cycle: find a target (start_pan/start_tilt, then scan) ->
    arm -> aim -> wait out the worst-case settle time -> re-detect from a
    FRESH capture (not the frame used to choose the aim point), correctly
    referenced against where the camera actually is -> re-aim to that
    refined position -> settle again -> final fresh check -> trigger, which
    re-validates FIRE_CONF_GATE itself against that final confidence.

    Two settle+re-check passes, not one: the first re-check's pixel offset
    is converted to an absolute angle relative to the initial aim point, so
    it's a refinement, not necessarily dead-on -- firing needs one more
    settle+check at the refined position rather than trusting that
    refinement blindly (bug found live 2026-08-07: firing used to happen at
    the ORIGINAL aim point, discarding the re-check's own refined position
    entirely).

    Always leaves the controller DISARMED on return. Returns True if a shot
    was fired, False if there was no target anywhere in the scan or the gate
    failed.
    """
    detection = find_target(start_pan, start_tilt)
    if detection is None:
        log.info("no detection anywhere in scan, nothing to arm for")
        return False
    _, pan, tilt = detection

    controller.arm()
    try:
        controller.begin_aim()
        aim(pan, tilt)
        time.sleep(SERVO_SETTLE_S)

        recheck = best_detection(near_center=True, ref_pan=pan, ref_tilt=tilt)
        if recheck is None:
            controller.abort_aim("no detection on fresh re-check")
            return False
        _, fresh_pan, fresh_tilt = recheck

        aim(fresh_pan, fresh_tilt)
        time.sleep(SERVO_SETTLE_S)

        final = best_detection(near_center=True, ref_pan=fresh_pan, ref_tilt=fresh_tilt)
        if final is None:
            controller.abort_aim("no detection on final re-check")
            return False
        final_conf, _, _ = final

        return controller.trigger(final_conf, dwell_s=MAX_DWELL_S)
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of shot cycle")


def run_auto_session(controller, idle_timeout, shot_budget):
    """
    --auto session controller. Layered on top of run_one_shot(), which stays
    identical between manual and auto use. Resting state between shots is
    always DISARMED; this loop re-arms per target programmatically instead
    of waiting on a human.

    Ends the session (returns) on: idle timeout with no target, shot budget
    reached, or any exception from a shot (treated as a fault -- the session
    does not shrug off an unexplained failure and keep firing at the next
    target). SIGINT/SIGTERM propagate through untouched, already forced
    safe by the controller's own signal handler.
    """
    log.info("AUTO session starting: idle_timeout=%.1fs shot_budget=%s", idle_timeout, shot_budget)
    shots_fired = 0
    last_target_at = time.monotonic()

    while True:
        detection = best_detection()
        if detection is None:
            if time.monotonic() - last_target_at > idle_timeout:
                log.info("AUTO session ending: idle timeout (%.1fs, no target)", idle_timeout)
                return
            continue
        last_target_at = time.monotonic()

        try:
            fired = run_one_shot(controller)
        except Exception as exc:
            log.error("AUTO session aborting on fault: %s", exc)
            return

        if fired:
            shots_fired += 1
            log.info("AUTO shot %d complete", shots_fired)
            if shot_budget is not None and shots_fired >= shot_budget:
                log.info("AUTO session ending: shot budget reached (%d)", shot_budget)
                return


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true",
                    help="Exercise the whole path and log intended pin transitions without driving GPIO.")
    p.add_argument("--auto", action="store_true",
                    help="Run a continuous session instead of a single shot.")
    p.add_argument("--confirm-auto", action="store_true",
                    help="Required together with --auto: starting an auto session is an explicit "
                         "action, not implied by --auto alone.")
    p.add_argument("--shots", type=int, default=10,
                    help="--auto only: hard cap on total shots fired this session.")
    p.add_argument("--idle-timeout", type=float, default=40.0,
                    help="--auto only: end the session after this many seconds with no valid target.")
    p.add_argument("--start-pan", type=float, default=PAN_CENTER,
                    help="Pan angle tried first before falling back to the scan grid.")
    p.add_argument("--start-tilt", type=float, default=TILT_CENTER,
                    help="Tilt angle tried first before falling back to the scan grid. "
                         "Clamped to TILT_MIN/TILT_MAX.")
    args = p.parse_args()

    if args.auto and not args.confirm_auto:
        sys.exit("--auto requires --confirm-auto: starting an auto session is an explicit action, "
                  "not something --auto alone should imply.")

    kit.servo[PAN].angle = PAN_CENTER
    kit.servo[TILT].angle = TILT_CENTER
    time.sleep(1)

    controller = FireController(dry_run=args.dry_run)
    try:
        if args.auto:
            run_auto_session(controller, args.idle_timeout, args.shots)
        else:
            run_one_shot(controller, args.start_pan, args.start_tilt)
    finally:
        controller.close()


if __name__ == "__main__":
    main()
