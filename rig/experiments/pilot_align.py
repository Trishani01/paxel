"""
Align using a low-power PILOT beam, then fire once at full power.

The discovery that makes this possible (operator, 2026-08-11): disconnecting
the signal wire leaves the driver input floating and produces a weak, clearly
visible beam that marks nothing. That means the driver's input is
PROPORTIONAL, not merely on/off -- so driving BCM18 with a low duty-cycle PWM
should give a software-controlled pilot beam at a fraction of firing power.

Why that matters. Every previous aiming approach had to PREDICT where the
beam would go, from constants that break whenever the rig moves:
  - HFOV/VFOV, which are wrong for this capture path (identical 3deg commands
    produced 21px then 37px of image motion -- mechanical slop, not optics)
  - a boresight pixel, which shifts with target distance
  - empirical trims, which silently absorb errors from all of the above
That is why the operator has had to hand-correct nearly every shot.

With a pilot beam we stop predicting and simply LOOK: the camera sees where
the beam is pointing right now, and we move until it sits on the weed. No FOV
constant, no boresight, no trims, and it re-calibrates itself implicitly on
every shot, so moving the rig costs nothing.

SAFETY
- The pilot leaves no mark on plant material, but it is still a Class 4
  emitter. It is safe for MATERIALS, not for EYES. Eye protection applies
  exactly as during full-power firing.
- The pilot and the fire controller both drive BCM18, so they can never be
  open at once. This script owns the pin for alignment, releases it, and only
  then hands it to FireController for the shot.
- The pilot is driven inside try/finally with signal and atexit handlers, so
  the duty cycle returns to 0 on any exit path -- same discipline as
  fire_control.py's pin-low guarantee.
"""
import argparse
import atexit
import logging
import math
import os
import signal
import time

import cv2
import numpy as np

import sys
from pathlib import Path

_RIG_DIR = Path(__file__).resolve().parent.parent
if str(_RIG_DIR) not in sys.path:
    sys.path.insert(0, str(_RIG_DIR))

from detect_and_aim import (
    find_targets, aim, capture, clamp, FRAME,
    PAN_CENTER, TILT_CENTER, PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX,
    HFOV, VFOV, SERVO_SETTLE_S,
)
from spot_align_fire import detect_target_px
from fire_control import FireController, FIRE_PIN_BCM, MAX_DWELL_S

log = logging.getLogger("pilot_align")

FIRE_SIGNAL = "/tmp/fire_now"
ABORT_SIGNAL = "/tmp/fire_abort"
WAIT_TIMEOUT_S = 180.0

# Measured 2026-08-11 by stepping duty/frequency/shutter and reading the blue
# channel. FREQUENCY IS CRITICAL: at 1kHz the driver cannot follow the pulses
# and the beam never appears (blue peak ~20 at ANY duty, indistinguishable
# from noise -- which is why the first pilot attempt failed). At 100Hz it
# tracks properly. 50Hz is worse again, almost certainly the short shutter
# landing in an off-phase.
#
# An 8ms shutter integrates several PWM cycles, which is what lets the duty
# drop to ~10-15% and still be seen (peak 50 vs a threshold of 35) -- low
# enough to leave no mark, matching the dim beam the operator observed from a
# floating signal wire.
PILOT_DUTY = 0.15
PWM_FREQ_HZ = 100
PILOT_EXPOSURE_US = 8000

MAX_ITERS = 6
HIT_TOLERANCE_PX = 20.0
DAMPING = 0.7
MAX_STEP_DEG = 25.0

INIT_PAN_GAIN = HFOV / 1280.0    # starting guess only; measured after 1st move
INIT_TILT_GAIN = VFOV / 720.0
GAIN_LO, GAIN_HI = 1e-4, 2.0

SPOT_MIN_BLUE = 35.0
SPOT_CORE_FRAC = 0.80


class Pilot:
    """Low duty-cycle PWM on the fire line. Owns BCM18 while open, so
    FireController must not exist at the same time."""

    def __init__(self, duty=PILOT_DUTY, pin=FIRE_PIN_BCM):
        from gpiozero import PWMOutputDevice
        self._dev = PWMOutputDevice(pin, initial_value=0.0, frequency=PWM_FREQ_HZ)
        self._duty = duty
        atexit.register(self.off)
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, self._on_signal)

    def on(self):
        self._dev.value = self._duty
        log.info("PILOT ON at %.0f%% duty -- dim, but still Class 4: eyes protected",
                 self._duty * 100)

    def off(self):
        try:
            self._dev.value = 0.0
        except Exception as exc:
            log.warning("pilot off no-op (%s)", exc)

    def _on_signal(self, signum, frame):
        self.off()
        raise SystemExit(128 + signum)

    def close(self):
        self.off()
        try:
            self._dev.close()
        finally:
            atexit.unregister(self.off)


def capture_short(shutter_us=PILOT_EXPOSURE_US):
    """rpicam-jpeg with a deliberately short shutter, for pilot-spot frames.

    Everything here uses rpicam-jpeg rather than picamera2. Measured tonight:
    the same scene and servo positions gave conf 0.73 detections through
    rpicam-jpeg and NOTHING at all through picamera2, so the picamera2 path was
    the reason pilot alignment kept reporting no target. rpicam-jpeg also
    auto-exposes per frame, which matters at night where one locked exposure
    cannot serve every servo position."""
    import subprocess
    subprocess.run([
        "rpicam-jpeg", "-o", FRAME, "-t", "700", "--width", "1280", "--height", "720",
        "-n", "--shutter", str(int(shutter_us)), "--gain", "1",
        "--lens-position", "3.0",
    ], check=True, capture_output=True)
    return cv2.imread(FRAME)


def detect_pilot_px(baseline, lit):
    """Blue-channel difference, largest saturated blob. Same method proven on
    the full-power spot (grayscale loses it -- 450nm is almost entirely blue,
    and averaging across three channels buried a peak of 255 down to 25)."""
    a = baseline[:, :, 0].astype(np.int16)
    b = lit[:, :, 0].astype(np.int16)
    diff = cv2.GaussianBlur(np.clip(b - a, 0, 255).astype(np.uint8), (5, 5), 0)
    peak = float(diff.max())
    if peak < SPOT_MIN_BLUE:
        log.info("pilot not seen (blue peak %.0f < %.0f) -- try a higher --duty",
                 peak, SPOT_MIN_BLUE)
        return None
    mask = (diff >= peak * SPOT_CORE_FRAC).astype(np.uint8)
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return float(cents[i][0]), float(cents[i][1]), peak, int(stats[i, cv2.CC_STAT_AREA])



def find_viewing_position(start_pan, start_tilt):
    """Sweep until the target is VISIBLE, and return the servo position we
    were sitting at when we saw it -- not a computed target angle.

    find_targets() returns where it thinks the target IS, derived from the
    boresight and FOV constants. Jumping straight there before looking was
    losing the target on iteration 1: those constants are wrong, so the jump
    lands the target outside the narrow strip of ground visible above the
    barrel, and the loop aborts before it can correct anything.

    Starting from a position where the target is known to be in view lets the
    closed loop do its job -- it only ever needs to see the target and the
    pilot in the same frame, and it measures its own gain from there."""
    from detect_and_aim import SCAN_PAN_STEP_DEG, SCAN_TILT_DROP_DEG
    # Operator constrained the useful tilt band to 85-115 on 2026-08-11, so
    # step DOWN from start_tilt rather than bracketing it -- 125 is outside
    # the band and was wasting a full pan sweep.
    tilts = []
    for t in (start_tilt, start_tilt - 10, start_tilt - 20):
        t = clamp(t, TILT_MIN, TILT_MAX)
        if t not in tilts:
            tilts.append(t)

    pans = list(dict.fromkeys(
        list(range(int(start_pan), int(PAN_MAX) + 1, SCAN_PAN_STEP_DEG)) +
        list(range(int(start_pan), int(PAN_MIN) - 1, -SCAN_PAN_STEP_DEG))
    ))

    for tilt in tilts:
        for pan in pans:
            aim(pan, tilt)
            time.sleep(1.0)
            det = detect_target_px(capture())
            if det is not None:
                log.info("target visible from pan=%d tilt=%.1f (conf=%.2f at px %.0f,%.0f)",
                         pan, tilt, det[0], det[1], det[2])
                return float(pan), float(tilt), det[0]
    return None


def align(pilot, pan, tilt):
    """Move until the pilot spot sits on the target. Returns (pan,tilt,conf)."""
    pan_gain, tilt_gain = INIT_PAN_GAIN, INIT_TILT_GAIN
    prev = None

    for i in range(1, MAX_ITERS + 1):
        aim(pan, tilt)
        time.sleep(SERVO_SETTLE_S)

        # 1. target, at normal exposure, pilot off
        pilot.off()
        det = detect_target_px(capture())
        if det is None:
            log.info("iter %d: target not visible at (%.1f,%.1f)", i, pan, tilt)
            return None
        conf, tx, ty = det

        # 2. pilot spot, at short exposure, differenced against pilot-off
        dark = capture_short()
        pilot.on()
        time.sleep(0.3)
        lit = capture_short()
        pilot.off()
        spot = detect_pilot_px(dark, lit)
        if spot is None:
            return None
        sx, sy, peak, area = spot

        ex, ey = tx - sx, ty - sy      # move the SPOT onto the TARGET
        err = math.hypot(ex, ey)
        log.info("iter %d: at (%.1f,%.1f) target=(%.0f,%.0f) pilot=(%.0f,%.0f) "
                 "err=(%.0f,%.0f)=%.0fpx  [blue peak %.0f, core %dpx, conf %.2f]",
                 i, pan, tilt, tx, ty, sx, sy, ex, ey, err, peak, area, conf)

        if err <= HIT_TOLERANCE_PX:
            log.info("ALIGNED after %d iteration(s): pilot %.0fpx from target", i, err)
            return pan, tilt, conf

        # Measure the true deg/px response from the last move -- this is what
        # makes the loop immune to the wrong FOV constants.
        if prev is not None:
            pex, pey, dp, dt = prev
            mx, my = pex - ex, pey - ey
            if abs(mx) > 3.0 and abs(dp) > 1e-6:
                pan_gain = clamp(abs(dp / mx), GAIN_LO, GAIN_HI)
            if abs(my) > 3.0 and abs(dt) > 1e-6:
                tilt_gain = clamp(abs(dt / my), GAIN_LO, GAIN_HI)
            log.info("       measured gain: pan %.4f tilt %.4f deg/px", pan_gain, tilt_gain)

        # Signs measured 2026-08-11: +pan moves image content RIGHT, +tilt DOWN.
        dpan = clamp(-ex * pan_gain * DAMPING, -MAX_STEP_DEG, MAX_STEP_DEG)
        dtilt = clamp(-ey * tilt_gain * DAMPING, -MAX_STEP_DEG, MAX_STEP_DEG)
        npan = clamp(pan + dpan, PAN_MIN, PAN_MAX)
        ntilt = clamp(tilt + dtilt, TILT_MIN, TILT_MAX)
        log.info("       moving pan %+.2f tilt %+.2f -> (%.1f,%.1f)", dpan, dtilt, npan, ntilt)
        prev = (ex, ey, npan - pan, ntilt - tilt)
        pan, tilt = npan, ntilt

    log.info("did not converge in %d iterations", MAX_ITERS)
    return None


def wait_for_approval():
    for f in (FIRE_SIGNAL, ABORT_SIGNAL):
        if os.path.exists(f):
            os.remove(f)
    waited = 0.0
    while waited < WAIT_TIMEOUT_S:
        if os.path.exists(ABORT_SIGNAL):
            os.remove(ABORT_SIGNAL)
            return False
        if os.path.exists(FIRE_SIGNAL):
            os.remove(FIRE_SIGNAL)
            return True
        time.sleep(0.2)
        waited += 0.2
    return False


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--dwell", type=float, default=MAX_DWELL_S)
    p.add_argument("--start-pan", type=float, default=PAN_CENTER)
    p.add_argument("--start-tilt", type=float, default=TILT_CENTER)
    p.add_argument("--duty", type=float, default=PILOT_DUTY,
                   help="Pilot duty cycle 0-1. Raise if the pilot is not detected; "
                        "keep as low as still visible to the camera.")
    p.add_argument("--no-scan", action="store_true")
    p.add_argument("--pilot-only", action="store_true",
                   help="Align and report, never fire. Use this first.")
    args = p.parse_args()

    found = find_viewing_position(args.start_pan, args.start_tilt)
    if found is None:
        log.info("no detection anywhere in scan")
        return
    pan, tilt, conf = found
    log.info("starting from a position where the target IS visible: "
             "pan=%.1f tilt=%.1f conf=%.2f", pan, tilt, conf)
    pilot = Pilot(duty=args.duty)
    try:
        result = align(pilot, pan, tilt)
    finally:
        pilot.close()        # release BCM18 before FireController claims it

    if result is None:
        log.info("alignment failed -- NOT firing")
        return
    fpan, ftilt, fconf = result

    if args.pilot_only:
        log.info("--pilot-only: aligned at pan=%.1f tilt=%.1f, not firing", fpan, ftilt)
        return

    log.info("READY at pan=%.1f tilt=%.1f -- touch %s to fire, %s to abort",
             fpan, ftilt, FIRE_SIGNAL, ABORT_SIGNAL)
    if not wait_for_approval():
        log.info("not approved -- nothing fired")
        return

    aim(fpan, ftilt)
    time.sleep(SERVO_SETTLE_S)
    controller = FireController()
    try:
        controller.arm()
        controller.begin_aim()
        fired = controller.trigger(fconf, dwell_s=args.dwell)
        log.info("FIRED at pan=%.1f tilt=%.1f" if fired else "gate failed", fpan, ftilt)
    finally:
        if controller.state != "DISARMED":
            controller.disarm("end of run")
        controller.close()


if __name__ == "__main__":
    main()
