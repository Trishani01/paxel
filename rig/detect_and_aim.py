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

# Reject any box clipped at the frame boundary -- a real, fully-visible
# weed shouldn't be touching the edge; a box that does is a partial view of
# something outside the frame. This is the same recurring edge artifact
# from 2026-08-04 (above) resurfacing 2026-08-07 in a different spot: with
# --single, an edge-clipped box could still win on raw confidence during
# the INITIAL scan, before near_center ever gets a chance to filter it at
# fire time. Applied to every detection, not just the fire-time re-check.
EDGE_MARGIN_PX = 5

PAN, TILT = 1, 0   # inverted 2026-07-30: 25kg tilt servo is on channel 0, pan on channel 1
PAN_MIN, PAN_MAX = 5, 175
TILT_MIN, TILT_MAX = 105, 160   # HARD LIMIT raised back 100->105 2026-08-07 per explicit
                                  # operator instruction. 115 was confirmed 2026-07-31 via
                                  # incremental hand-held testing; 100-115 NOT verified the
                                  # same careful way -- operator's direct call throughout,
                                  # made with awareness of the prior servo failure history
                                  # in this range. 125 = level.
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

# Search scan: sweeps pan across its FULL physical range (PAN_MIN..PAN_MAX)
# at start_tilt, recording every detection (not stopping at the first hit)
# so multiple weeds can all be fired at. Only scans the second tilt
# (dropped by SCAN_TILT_DROP_DEG, clamped to TILT_MIN -- fine to land
# exactly on the hard limit, never under it) if the first tilt found
# NOTHING at all -- speed optimization 2026-08-07, the common case is the
# target is near start_tilt and a second full sweep is wasted time.
# SCAN_PAN_STEP_DEG stays under HFOV (16.4deg) so consecutive frames still
# overlap -- no gaps in coverage despite the wider step than before.
# Coarse settle only (SCAN_SETTLE_S) -- these positions are for FINDING
# candidates, not firing. Whatever positions are found still go through the
# full SERVO_SETTLE_S + fresh re-check + gate before any fire.
SCAN_PAN_STEP_DEG = 15
SCAN_TILT_DROP_DEG = 20   # clamped to TILT_MIN -- may land exactly on it

# find_targets(wide_scan=False) quick local check: start_pan +- this,
# 3 points total, stops at first hit. Not the full sweep above.
QUICK_SCAN_RADIUS_DEG = 15
SCAN_SETTLE_S = 0.5

# Two detections are treated as the SAME physical target (not fired at
# twice) if their computed absolute pan/tilt are within this of each other.
# Adjacent scan steps commonly re-detect the same weed from a slightly
# different angle -- this is a coarse heuristic, not object tracking.
DEDUP_TOLERANCE_DEG = 8.0

# Camera-nozzle parallax (tilt plane only, no pan offset): camera sits
# CAM_PERPENDICULAR_CM above the nozzle vertically, 11cm behind it along the
# beam axis. Correction = atan(perpendicular_offset / camera_to_target),
# camera_to_target = standoff + along-axis offset. Valid at ~5cm standoff;
# re-derive if standoff changes. Sign unverified -- confirm empirically
# (predicted vs actual burn mark) before trusting at full power.
# CAM_PERPENDICULAR_CM corrected 1.5->3.25cm 2026-08-07 per operator's
# direct physical measurement -- the 1.5cm figure was wrong (stale from
# before the rig was relocated), and the empirical tilt trim below was
# reset to 0 at the same time since it had been compensating for the wrong
# constant. Re-derive the trim fresh from here.
STANDOFF_CM = 5.0
CAM_ALONG_AXIS_CM = 11.0
CAM_PERPENDICULAR_CM = 3.25
TILT_PARALLAX_DEG = math.degrees(math.atan(CAM_PERPENDICULAR_CM / (STANDOFF_CM + CAM_ALONG_AXIS_CM)))

# Pan-axis geometric offset (nozzle tip vs its true pan rotation axis) --
# separate from camera-nozzle parallax above, and NOT previously modeled
# (old notes assumed "no pan offset", which this measurement contradicts).
# Measured 2026-08-07 via a fixed-angle, no-camera shot (char_test.py
# --pan 90 --tilt 125): at exactly 0.9cm standoff, a direct pan=90 command
# landed 0.3cm right of true center, no detection noise involved. Modeled
# the same way as the tilt parallax -- atan(offset/standoff) -- so it
# scales correctly at whatever the real firing distance turns out to be,
# instead of a flat degrees guess that would be wrong at a different range.
PAN_LATERAL_OFFSET_CM = 0.3
PAN_PARALLAX_DEG = math.degrees(math.atan(PAN_LATERAL_OFFSET_CM / STANDOFF_CM))

# Empirical trim on top of the physics-model parallax above, from live
# fire-and-measure iteration -- NOT derived, measured, and NOT distance-
# calibrated (no reliable standoff was available to convert cm to degrees
# properly -- these use a rough ~1deg/cm ratio from the data points we
# have). RESET to 0 2026-08-07 when CAM_PERPENDICULAR_CM was corrected
# 1.5->3.25cm -- the prior -2.5deg had been compensating for the wrong
# physics constant, so it no longer means anything against the corrected
# baseline. Re-derived after the parallax-compounding bug fix + pan
# parallax model: two shots landed within 2.5mm of target (both axes) --
# +0.25deg applied. Next shot still landed 1cm low -> another +1.0deg
# added on top (total +1.25). Then operator manually walked a live target
# in via direct fixed-angle commands (char_test.py --pan/--tilt) to a
# confirmed hit at pan=114.0/tilt=126.0, while the detection pipeline's
# nozzle_fire_angle() for that same physical target had computed pan=112.0/
# tilt=117.7 -- a clean, ground-truth residual of pan +2.0deg, tilt +8.3deg,
# added on top here (total tilt +9.55). Tilt residual this large suggests
# STANDOFF_CM (still an unverified 5.0cm guess) is significantly wrong for
# this real setup -- worth re-deriving the physics constant properly next,
# rather than continuing to stack empirical trim indefinitely.
TILT_EMPIRICAL_TRIM_DEG = 9.55

# See TILT_EMPIRICAL_TRIM_DEG above -- same live-calibration caveats apply,
# including the ground-truth +2.0deg residual folded in here (total +2.25).
# Positive = correct a target that landed too far right.
PAN_EMPIRICAL_TRIM_DEG = 2.25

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
    """Converts a pixel offset to an absolute CAMERA pan/tilt -- pure
    geometry, no parallax/trim. ref_pan/ref_tilt is where the camera
    actually was pointed when the frame was captured -- NOT necessarily
    PAN_CENTER/TILT_CENTER (bug found live 2026-08-07: this used to
    hardcode PAN_CENTER/TILT_CENTER regardless of real camera position).

    Deliberately does NOT include TILT_PARALLAX_DEG/*_EMPIRICAL_TRIM_DEG:
    aim() moves camera and nozzle together on the same servos, so if this
    returned the nozzle-offset angle, commanding the assembly there would
    push the CAMERA itself off-target by the parallax amount -- then the
    next capture shows the target off-center by ~that same amount, and
    re-applying the offset on top compounds it every iteration instead of
    converging (found live 2026-08-07 once CAM_PERPENDICULAR_CM was
    corrected to 3.25cm and the drift became large enough to blow the
    near-center gate every time). Fix: this function converges the CAMERA
    on the target; nozzle_fire_angle() below applies the fixed offset
    exactly once, as the last step before firing."""
    pan  = ref_pan  - ((x - w/2) / w) * HFOV
    tilt = ref_tilt - ((y - h/2) / h) * VFOV
    return clamp(pan, PAN_MIN, PAN_MAX), clamp(tilt, TILT_MIN, TILT_MAX)


def nozzle_fire_angle(camera_pan, camera_tilt):
    """Applies the camera-nozzle parallax + empirical trim ONCE, on a
    camera angle that has already converged on the target (near_center
    passed). This is the angle to actually aim() at and fire from -- do
    not feed this back into pixel_to_angles' ref_pan/ref_tilt, and don't
    re-check confidence from here (the camera itself is no longer centered
    on the target after this shift, by design)."""
    pan = camera_pan + PAN_PARALLAX_DEG + PAN_EMPIRICAL_TRIM_DEG
    tilt = camera_tilt + TILT_PARALLAX_DEG + TILT_EMPIRICAL_TRIM_DEG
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

    def not_clipped(b):
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
        return (x1 > EDGE_MARGIN_PX and y1 > EDGE_MARGIN_PX and
                x2 < w - EDGE_MARGIN_PX and y2 < h - EDGE_MARGIN_PX)

    candidates = [b for b in boxes if not_clipped(b)]
    if not candidates:
        return None

    if near_center:
        cx, cy = w / 2, h / 2
        max_dist = RECHECK_CENTER_TOLERANCE_FRAC * min(w, h)

        def near(b):
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            bx, by = (x1 + x2) / 2, (y1 + y2) / 2
            return ((bx - cx) ** 2 + (by - cy) ** 2) ** 0.5 <= max_dist

        candidates = [b for b in candidates if near(b)]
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


def find_targets(start_pan=PAN_CENTER, start_tilt=TILT_CENTER, wide_scan=True):
    """
    wide_scan=False: quick local check only -- start_pan, then +-
    QUICK_SCAN_RADIUS_DEG either side (3 points total, not the full
    PAN_MIN..PAN_MAX sweep). Stops at the first hit. For when the target is
    known to be roughly at start_pan/start_tilt already ("under your
    nose") and a multi-minute full-range search is wasted time. 2026-08-07,
    operator request during focused single-weed testing.

    wide_scan=True (default): full scan for ALL targets in range -- does
    NOT stop at the first hit. Sweeps pan across its complete physical
    range (PAN_MIN..PAN_MAX) at start_tilt, recording every detection,
    deduplicated by DEDUP_TOLERANCE_DEG so the same physical weed seen from
    adjacent scan angles isn't recorded twice. Only if that whole sweep
    finds NOTHING does it repeat the pan sweep at a tilt dropped by
    SCAN_TILT_DROP_DEG (clamped to TILT_MIN -- fine to land exactly on the
    hard limit, never under it) -- skipping the second tilt when the first
    already found something is a deliberate speed tradeoff.

    Returns a list of (conf, pan, tilt), possibly empty. Coarse settle only
    (SCAN_SETTLE_S) -- these are candidates, not fire positions. Every one
    still goes through the full SERVO_SETTLE_S + fresh re-check + gate
    before firing.
    """
    start_tilt = clamp(start_tilt, TILT_MIN, TILT_MAX)
    found = []

    if not wide_scan:
        for pan in (start_pan, start_pan + QUICK_SCAN_RADIUS_DEG, start_pan - QUICK_SCAN_RADIUS_DEG):
            pan = clamp(pan, PAN_MIN, PAN_MAX)
            aim(pan, start_tilt)
            time.sleep(SCAN_SETTLE_S)
            detection = best_detection(ref_pan=pan, ref_tilt=start_tilt)
            if detection is not None:
                return [detection]
        return []

    def record(detection):
        if detection is None:
            return
        conf, pan, tilt = detection
        for _, p, t in found:
            if abs(p - pan) < DEDUP_TOLERANCE_DEG and abs(t - tilt) < DEDUP_TOLERANCE_DEG:
                return
        found.append(detection)
        log.info("target #%d recorded: conf=%.2f pan=%.1f tilt=%.1f", len(found), conf, pan, tilt)

    def sweep_pan(tilt):
        pans = list(dict.fromkeys(
            list(range(int(start_pan), int(PAN_MAX) + 1, SCAN_PAN_STEP_DEG)) +
            list(range(int(start_pan), int(PAN_MIN) - 1, -SCAN_PAN_STEP_DEG))
        ))
        for pan in pans:
            aim(pan, tilt)
            time.sleep(SCAN_SETTLE_S)
            record(best_detection(ref_pan=pan, ref_tilt=tilt))

    tilts = list(dict.fromkeys([
        clamp(start_tilt, TILT_MIN, TILT_MAX),
        clamp(start_tilt - SCAN_TILT_DROP_DEG, TILT_MIN, TILT_MAX),
        clamp(start_tilt + SCAN_TILT_DROP_DEG, TILT_MIN, TILT_MAX),
    ]))
    for tilt in tilts:
        sweep_pan(tilt)
        if found:
            break
        log.info("nothing at tilt=%.1f, trying next tilt level", tilt)

    log.info("scan complete: %d distinct target(s) found", len(found))
    return found


def find_target(start_pan=PAN_CENTER, start_tilt=TILT_CENTER):
    """Back-compat single-target wrapper around find_targets() -- returns
    the first-recorded detection, or None."""
    targets = find_targets(start_pan, start_tilt)
    return targets[0] if targets else None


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
        final_conf, final_pan, final_tilt = final

        nozzle_pan, nozzle_tilt = nozzle_fire_angle(final_pan, final_tilt)
        aim(nozzle_pan, nozzle_tilt)
        time.sleep(SERVO_SETTLE_S)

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
