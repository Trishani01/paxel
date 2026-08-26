from adafruit_servokit import ServoKit
from ultralytics import YOLO
import subprocess, time, argparse, logging, sys, math
import cv2

from fire_control import FireController, FireFault, FIRE_CONF_GATE, SERVO_SETTLE_S, MAX_DWELL_S

log = logging.getLogger("detect_and_aim")

# --- config ---
MODEL = "../weights/best.pt"   # fixed 2026-07-31: stale path from pre-merge ~/orchard layout
FRAME = "/home/pi/orchard/frame.jpg"
MODEL_CONF = 0.20    # YOLO inference threshold -- distinct from FIRE_CONF_GATE
                      # (fire_control.py), which is re-checked again at fire time
LOW_BIAS = 0.8        # aim toward crown, not box center

# Fire-time re-check must be validated by a detection of the SAME target,
# not just any confident box anywhere in the new frame. After aim() moves
# the servos, the camera is now pointed at where the target should be, so
# a genuine re-detection of it should land near frame center -- a confident
# box far from center at that point is a different object (bug found live
# 2026-08-04: re-check picked up a recurring edge-of-frame detection and
# fired on its confidence while aiming at the original, unrelated box).
# Widened 0.35 -> 0.9 on 2026-08-11. With a large TILT_BORESIGHT_TRIM_DEG the
# aim deliberately sits ~450px off the boresight, so a tight tolerance here
# rejects the target every time ("lost before firing") no matter how good the
# detection is. TRADEOFF, stated plainly: this check no longer verifies "the
# same target is still where we aimed" -- it now only verifies "a target is
# still visible somewhere in frame", so it can be satisfied by a DIFFERENT
# nearby weed. Tighten again once the trim is folded into the boresight pixel.
RECHECK_CENTER_TOLERANCE_FRAC = 0.5   # fraction of min(w,h) from the boresight

# BORESIGHT: the pixel where the beam actually lands, measured directly by
# firing a pulse and photographing it (spot_probe.py). Three pulses on
# 2026-08-11 gave (653,212), (668,217), (677,216) -- repeatable, because the
# emitter is rigidly bolted to the camera, so its impact point sits at a
# fixed pixel regardless of where the assembly is pointed.
#
# This REPLACES the whole camera->nozzle geometry model. Aiming is now just
# "drive the servos until the weed sits on this pixel"; when it does, the
# beam is physically on it. No parallax formula, no standoff constant, no
# hand-measured offsets -- one number, obtained by observation, re-measurable
# in one pulse whenever the rig is disturbed.
#
# It also explains the failure history: the code previously drove targets to
# FRAME CENTRE (640,360), which is 144px below this and sits inside the
# barrel silhouette -- so targets were being driven into the occluded region
# until they disappeared ("lost before firing"), and the empirical tilt trim
# kept climbing toward ~+15deg trying to compensate for exactly this offset.
#
# Re-measure with spot_probe.py if the camera or emitter is remounted, or if
# the working standoff changes materially (the spot's pixel does shift with
# target distance, since camera and beam are not coaxial).
# Re-measured 2026-08-11 at the current rig position: (646, 198). The prior
# value (677, 216) had drifted only 31px -- which importantly RULES OUT a
# stale boresight as the cause of the large aiming errors, since a +15.7deg
# pan trim is ~1225px at HFOV=16.4. The boresight is sound; the pixel->degree
# conversion is not. See aim_converge.py, which closes the loop on camera
# feedback and needs no FOV constant at all.
BORESIGHT_PX_X = 646.0
BORESIGHT_PX_Y = 198.0

# Small operator-observed residual applied AFTER the boresight conversion.
# 2026-08-11: first boresight-aimed shot landed "very close", operator
# called for ~2deg less tilt.
#
# Deliberately kept separate from BORESIGHT_PX_Y rather than folded into it,
# because the two disagree: at VFOV=9.2deg over 720px, 1deg = 78px, so 2deg
# would be ~156px -- yet the measured boresight (216) and that shot's target
# aim-point (~196) differed by only ~20px (~0.26deg). Both cannot be right.
# Folding an inferred 2deg into a directly measured pixel would destroy the
# one number we actually observed.
#
# If this trim stays small, it is just servo//mount slop and is fine. If it
# has to keep growing, that is evidence VFOV (or HFOV) is mis-calibrated for
# this capture path -- re-measure those rather than inflating this.
#
# 2026-08-11, first properly MEASURED miss (paper scale placed at target):
# shot landed 0.8cm high. With a ~12cm lever arm from the rotation axis to
# the target, atan(0.8/12) = 3.8deg, so -3.8 added here (total -5.8).
# Cross-checked against the two preceding shots: tilt 125.5 was called "very
# close" and tilt 121.7 (3.8deg lower) measured 0.8cm high, implying ~3.8deg
# per 0.8cm -- consistent with the 12cm lever arm, so the geometry and the
# observation agree.
#
# Note this trim is now larger than the boresight conversion it corrects,
# which is the signal described above: VFOV=9.2 is probably wrong for this
# capture path. Re-measuring FOV is the principled next step rather than
# growing this further.
#
# VALIDATED 2026-08-11: with this trim, a shot at pan=77.3 tilt=119.6 landed
# DEAD CENTRE on the target (measured against a paper scale).
#
# This validation is tied to a ~2.5cm nozzle-to-target standoff. It does NOT
# transfer unchanged to other distances: camera and beam are not coaxial, so
# the beam's impact pixel moves as range changes. The camera->impact angle is
# atan(3.25/(11+standoff)) -- 13.5deg at 2.5cm but 15.1deg at 1cm, so
# dropping to a 1cm standoff shifts the required correction by ~1.65deg.
# After any change in working height, re-measure the boresight with
# spot_probe.py (one pulse) and re-verify with a single shot.
# 2026-08-11, derived from a DEAD-CENTRE hit: the scan computed a firing angle
# of (64.3, 97.3) but the shot that actually landed dead centre was at
# (80, 107) -- a residual of +15.7 pan, +9.7 tilt, folded in here. Then the
# rig was moved in closer and the operator measured the target 0.8cm lower;
# at the 0.2cm/deg ratio confirmed twice (0.8cm/3.8deg and 2cm/10deg) that is
# -4 deg of tilt, giving -0.1 net.
#
# The pan residual being this large (15.7deg ~= 1225px at HFOV=16.4) is itself
# evidence BORESIGHT_PX_X and/or HFOV are wrong -- folding it into the
# boresight would put it at x=-548, off the frame. Kept as a trim because it
# is what empirically hits, but the underlying constants still need a proper
# re-measure.
TILT_BORESIGHT_TRIM_DEG = 0.0
# BOTH ZEROED 2026-08-11. aim_converge.py showed the raw camera solution is
# already within ~28px of the boresight with no trim at all, i.e. accurate to
# well under a degree. The trims that had accumulated (+15.7 pan) were not
# correcting a real offset -- they were compensating for shots taken at the
# WRONG target and for a stale-boresight theory that re-measurement disproved
# (the boresight had drifted only 31px). Applying them actively caused the
# misses. Do not re-add a trim without a converged-loop measurement showing a
# genuine residual.
PAN_BORESIGHT_TRIM_DEG = 0.0

# Reject any box clipped at the frame boundary -- a real, fully-visible
# weed shouldn't be touching the edge; a box that does is a partial view of
# something outside the frame. This is the same recurring edge artifact
# from 2026-08-04 (above) resurfacing 2026-08-07 in a different spot: with
# --single, an edge-clipped box could still win on raw confidence during
# the INITIAL scan, before near_center ever gets a chance to filter it at
# fire time. Applied to every detection, not just the fire-time re-check.
EDGE_MARGIN_PX = 5

PAN, TILT = 1, 0   # inverted 2026-07-30: 25kg tilt servo is on channel 0, pan on channel 1
PAN_MIN, PAN_MAX = 8, 250   # In the 270-degree scale (see PAN_ACTUATION_RANGE).
                              # The old 5-165 range was in the 180 scale and the 165
                              # was a cable limit, since resolved. 250 rather than 270
                              # leaves margin before the mechanical stop, where a servo
                              # is most likely to stall and strip -- which is how the
                              # original tilt servo was destroyed.
TILT_MIN, TILT_MAX = 85, 160   # HARD LIMIT: 90 on 2026-08-10, lowered to 85 on 2026-08-11,
                                  # both per explicit operator instruction for the current rig
                                  # placement (rig moved in close to the weed, so targets now
                                  # compute to much lower tilts -- ~99 rather than ~120).
                                  # The 105/115 limits from the prior setup no longer apply.
                                  # NOTE: the "90 = straight down, confirmed unsafe" warning
                                  # below is from the ORIGINAL bench geometry and does not
                                  # describe this rig -- 85 is deliberate here, not an oversight.
PAN_CENTER, TILT_CENTER = 90, 145   # TILT_CENTER=145: search-from-level default
                                     # for normal range. 125 is the spirit-level
                                     # "level" reference (still true), but at this
                                     # ~4cm close-range bench standoff 125 frames
                                     # the target poorly (conf ~0.28) vs 145 (conf
                                     # 0.65) -- 145 is the practical search default.
                                     # 90 (straight down) and 45 (hit the mounting
                                     # plate) remain confirmed unsafe.
# CORRECTED 2026-08-11 from 16.4/9.2 -- those were wrong by ~4x and are the
# single biggest cause of this rig's aiming history.
#
# Derived from a pilot-beam observation: the pilot showed the beam 403px from
# the target; a 5.2deg move computed with HFOV=16.4 left ~3cm (~15deg) still
# to go, so 403px actually needs ~20deg => ~0.05 deg/px => HFOV ~64deg. That
# matches the Camera Module 3 standard lens (~66deg HFOV), which is the real
# corroboration -- 16.4 was never physically plausible for this camera.
#
# VFOV derived for the 16:9 crop: 2*atan(tan(HFOV/2) * 720/1280).
#
# This also explains the symptoms: every predicted move came out ~4x too
# small, which looked like servo deadband ("3deg produced almost no image
# motion"), drove the empirical trims ever larger, and made the closed loop
# infer absurd gains and overshoot.
HFOV = 66.0
VFOV = math.degrees(2 * math.atan(math.tan(math.radians(HFOV / 2)) * 720 / 1280))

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

# SUPERSEDED 2026-08-11 by BORESIGHT_PX_* above.
#
# This is where the camera->nozzle parallax model used to live: STANDOFF_CM,
# CAM_ALONG_AXIS_CM, CAM_PERPENDICULAR_CM, PAN_LATERAL_OFFSET_CM, the two
# atan() corrections derived from them, and a pair of empirical trims
# stacked on top. All of it is gone, deliberately.
#
# Why it was removed rather than left in place: it never converged. At this
# rig's ~1cm working distance, atan(offset/range) sits on its steep limb, so
# hand-measured centimetre constants swung the aim by many degrees and every
# remount invalidated them. Worse, the two axes had silently inconsistent
# formulas (pan omitted the along-axis term, over-rotating by ~15deg), and
# the trims had been absorbing a mixture of that bug, a tilt-clamp artifact,
# and the frame-centre-vs-boresight offset -- so the numbers were fitting
# noise, not geometry.
#
# The boresight pixel measures the same thing directly, in one pulse, with
# no model and no assumption about standoff. Do not reintroduce a parallax
# term on top of it; that would double-count the correction.

# PAN is a 270-degree servo (operator-confirmed 2026-08-26); TILT is not, and
# is deliberately left at the library default of 180.
#
# actuation_range does NOT change the servo's endpoints -- it changes how an
# angle number maps onto pulse width. Raising pan from 180 to 270 therefore
# RE-SCALES every pan angle: a given physical position that used to be angle X
# is now angle X * 270/180 = X * 1.5. Any pan value recorded before this change
# points somewhere else now.
PAN_ACTUATION_RANGE = 270
PAN_ANGLE_SCALE = PAN_ACTUATION_RANGE / 180.0   # old pan angle * this = new

kit = ServoKit(channels=16)
kit.servo[PAN].actuation_range = PAN_ACTUATION_RANGE
model = YOLO(MODEL)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# Fixed focus, in dioptres (1/metres). Measured 2026-08-14 on the overhead
# mast: autofocus locks onto the emitter body, which is far nearer than the
# soil, leaving the ground soft -- soil-region sharpness 50 on autofocus
# versus 444 at 3.0 dpt, and detections that failed entirely came back.
LENS_POSITION_DPT = 3.0


def capture():
    subprocess.run([
        "rpicam-jpeg", "-o", FRAME, "-t", "1500", "--width", "1280", "--height", "720", "-n",
        "--lens-position", str(LENS_POSITION_DPT),
    ], check=True, capture_output=True)
    return cv2.imread(FRAME)


def pixel_to_angles(x, y, w, h, ref_pan=PAN_CENTER, ref_tilt=TILT_CENTER):
    """Converts a target's pixel position into the pan/tilt that puts the
    BEAM on it. Returns a firing angle directly -- there is no separate
    nozzle-offset step to apply afterwards.

    Referenced to BORESIGHT_PX_* (the measured pixel where the beam lands),
    not to frame centre. That single substitution is what replaced the old
    parallax model: driving the target onto the boresight pixel puts the
    beam on the target by definition, at whatever the working distance
    happens to be, with no offset constants involved.

    ref_pan/ref_tilt is where the camera actually was pointed when the
    frame was captured -- NOT necessarily PAN_CENTER/TILT_CENTER (bug found
    live 2026-08-07: this used to hardcode those regardless of the camera's
    real position, so every scan-grid hit computed a wrong absolute angle).

    Do not add a parallax/offset term to the result -- the boresight
    reference already accounts for it, and adding one would double-count."""
    pan  = ref_pan  - ((x - BORESIGHT_PX_X) / w) * HFOV
    tilt = ref_tilt - ((y - BORESIGHT_PX_Y) / h) * VFOV
    return clamp(pan, PAN_MIN, PAN_MAX), clamp(tilt, TILT_MIN, TILT_MAX)


def nozzle_fire_angle(camera_pan, camera_tilt):
    """Applies the boresight trim ONCE, as the last step before firing, to an
    angle at which the camera has already VERIFIED the target.

    Why the trim lives here and not in pixel_to_angles() (regression found
    live 2026-08-11): camera and emitter move together on one pair of servos,
    so folding the trim into pixel_to_angles() tilts the camera 5.8deg past
    the target before the verification capture -- which pushes the target out
    of the narrow strip of ground visible above the barrel. YOLO then saw
    nothing at all and every shot aborted "lost before firing", regardless of
    confidence thresholds or re-check tolerance.

    Correct order, which find_and_wait_fire.py already implements: converge
    the camera on the target and verify it there (target on the boresight
    pixel, plainly visible), THEN offset by the trim and fire immediately.
    Do not re-check confidence after this call -- by design the camera is no
    longer looking at the target once the offset is applied."""
    return (clamp(camera_pan + PAN_BORESIGHT_TRIM_DEG, PAN_MIN, PAN_MAX),
            clamp(camera_tilt + TILT_BORESIGHT_TRIM_DEG, TILT_MIN, TILT_MAX))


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
        # Boresight, not frame centre: frame centre sits inside the barrel
        # silhouette on this rig, so centring on it both hides the target
        # and rejects the valid detections in the visible strip above it.
        cx, cy = BORESIGHT_PX_X, BORESIGHT_PX_Y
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
