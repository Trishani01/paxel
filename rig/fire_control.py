"""
Fire-control state machine for the laser fire line (BCM18 / physical pin 12).

The emitter stays physically disconnected during bench development (see
CLAUDE.md) -- this module is built and exercised cold. Every transition
below is exactly what would happen with real hardware wired up; --dry-run
only swaps what drives the pin, never the logic that decides to.

States: DISARMED -> ARMED_IDLE -> AIMING -> FIRING -> DISARMED (always,
whether the shot fired or was aborted -- single-shot auto-disarm is the
default in every path). Any state can be forced to DISARMED via FAULT.

THE PIN-LOW GUARANTEE
The one thing that matters -- the physical line never staying high
unattended -- lives entirely in `_emergency_low()`. That function takes NO
lock and depends on nothing else in this class, because it has to be
reachable even if the thread that would normally manage state is stuck,
mid-transition, or gone. It is wired in from five independent triggers:

  1. Unconditional call the instant the line is claimed in __init__, before
     anything else can go wrong (closes the "previous crashed run left it
     high" gap).
  2. A try/except/finally around the actual high-drive window in trigger(),
     covering normal completion and any Python-level exception there.
  3. Signal handlers for SIGINT and SIGTERM installed in __init__. SIGINT
     already raises KeyboardInterrupt by default, but SIGTERM does NOT run
     finally/atexit on its own -- installing a handler is what makes it do
     so, routing both through the same emergency path before re-raising as
     SystemExit.
  4. An atexit backstop, registered right after the line is claimed, as a
     catch-all for any exit path that unwinds past #2/#3 (e.g. a stray
     sys.exit() in a dependency).
  5. A threading.Timer watchdog started at the top of every trigger() call,
     independent of the firing thread. It calls _emergency_low on its own
     schedule regardless of what the main thread is doing -- that's the
     whole point of it, so it deliberately does not take the state lock.

None of the above covers SIGKILL, a power loss, a kernel panic, or a
C-level segfault in a native extension -- nothing running in the
interpreter survives those, by construction. The only real guarantee
against that category is a hardware pull-down at the LASER TREE driver's
fire input, external to the Pi. Confirmed on this Pi: BCM18 currently has
no pull configured and is unclaimed by any overlay, so until that
hardware pull-down exists, the line floats at boot -- software cannot
close that window, only the shortest possible time to first claiming it.
"""

import atexit
import logging
import signal
import threading
import time

log = logging.getLogger("fire_control")

FIRE_PIN_BCM = 18

# Fire-confidence gate. BENCH value only -- train-6 detections run
# 0.25-0.50, and false fires at the low end of that range were hitting bare
# soil. This is deliberately separate from MODEL_CONF (the YOLO inference
# cutoff in detect_and_aim.py, currently 0.25): that filters what the model
# reports at all, this is a second, higher gate re-checked again at fire
# time. Do not conflate the two, and do not treat this as a production
# number.
FIRE_CONF_GATE = 0.30

# Worst-case servo settle time. MG996R has no position feedback, so this is
# not a proof of settling, only an estimate.
#
# STALE as of 2026-07-30 -- DO NOT TRUST. The value below (6.0s) was
# measured 2026-07-29 against the OLD tilt servo (a since-failed MG996R)
# and the OLD emitter mounting (cantilevered further from the tilt pivot).
# Both the servo (now a 25kg-rated unit) and the mount geometry (emitter
# moved closer to the pivot point) have changed since, which changes the
# torque/inertia profile this number was measured against. Re-run
# measure_settle.py on the current hardware and replace this value before
# relying on it as a safety gate.
SERVO_SETTLE_S = 6.0

# Hard per-shot dwell cap. Raised to 3s for early live testing so a human
# can actually observe/measure the pulse (multimeter, LED) before wiring
# the real driver. Still not a confirmed production bench value -- revisit
# once you're past pin-level verification.
MAX_DWELL_S = 3.0

# Extra time the independent watchdog waits past MAX_DWELL_S before forcing
# the pin low itself. The watchdog, not the firing thread's own sleep, is
# what actually guarantees the hard cutoff.
WATCHDOG_MARGIN_S = 0.10

# Defensive-only: ARMED_IDLE must transition to AIMING promptly. In the
# current control flow begin_aim() is always called immediately after
# arm(), so this should never actually trip -- it exists as insurance
# against a future caller that arms and then stalls before aiming.
ARM_STALL_TIMEOUT_S = 3.0


class FireFault(Exception):
    """Raised when a state transition is invalid or a fault occurred during firing."""


class FireLine:
    """Interface for the physical fire pin. Real and dry-run implementations
    share it so the state machine itself never branches on dry_run."""

    def set_high(self):
        raise NotImplementedError

    def set_low(self):
        raise NotImplementedError

    def close(self):
        pass


class RealFireLine(FireLine):
    def __init__(self, bcm_pin):
        from gpiozero import DigitalOutputDevice
        # initial_value=False drives the line low the instant it's claimed.
        self._dev = DigitalOutputDevice(bcm_pin, initial_value=False)

    def set_high(self):
        self._dev.on()

    def set_low(self):
        self._dev.off()

    def close(self):
        self._dev.off()
        self._dev.close()


class DryRunFireLine(FireLine):
    """Logs intended transitions. Never touches real hardware."""

    def __init__(self, bcm_pin):
        self._pin = bcm_pin
        log.info("DRY-RUN: fire line on BCM%d initialized (low)", bcm_pin)

    def set_high(self):
        log.info("DRY-RUN: BCM%d -> HIGH", self._pin)

    def set_low(self):
        log.info("DRY-RUN: BCM%d -> LOW", self._pin)

    def close(self):
        log.info("DRY-RUN: BCM%d released (low)", self._pin)


class FireController:
    """One instance per process. See module docstring for the pin-low
    guarantee design; this class implements the DISARMED/ARMED_IDLE/AIMING/
    FIRING state machine on top of it."""

    def __init__(self, dry_run=False, pin=FIRE_PIN_BCM):
        self._line = DryRunFireLine(pin) if dry_run else RealFireLine(pin)
        self._state = "DISARMED"
        self._lock = threading.RLock()
        self._armed_at = None
        self._fault = None

        self._line.set_low()  # Layer 1: unconditional, before anything else.
        atexit.register(self._emergency_low, "atexit backstop")
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)

    # -- the guarantee itself --------------------------------------------

    def _emergency_low(self, reason):
        """No lock, on purpose -- must be reachable even if whatever thread
        normally holds the state lock is stuck or gone. See module docstring.
        Must never itself raise: a safety backstop that can throw is not a
        safety backstop. If the line is already closed (e.g. this is the
        atexit backstop firing after an explicit close() already ran), that
        just means it's already safe -- swallow it."""
        try:
            self._line.set_low()
        except Exception as exc:
            log.warning("emergency low no-op, line already closed (%s)", exc)
        finally:
            self._state = "DISARMED"
        log.warning("fire line forced LOW (%s)", reason)

    def _on_signal(self, signum, frame):
        self._emergency_low(f"signal {signum}")
        raise SystemExit(128 + signum)

    def _enter_fault(self, reason):
        self._fault = reason
        self._emergency_low(f"fault: {reason}")
        log.error("FAULT (%s)", reason)

    # -- state machine ------------------------------------------------------

    @property
    def state(self):
        return self._state

    def arm(self):
        with self._lock:
            if self._fault:
                raise FireFault(f"cannot arm: unresolved fault ({self._fault})")
            if self._state != "DISARMED":
                raise FireFault(f"cannot arm from state {self._state}")
            self._state = "ARMED_IDLE"
            self._armed_at = time.monotonic()
        log.info("ARMED")

    def disarm(self, reason="explicit disarm"):
        with self._lock:
            self._line.set_low()
            self._state = "DISARMED"
            self._armed_at = None
        log.info("DISARMED (%s)", reason)

    def clear_fault(self):
        with self._lock:
            self._fault = None
        log.info("fault cleared")

    def begin_aim(self):
        with self._lock:
            if self._state != "ARMED_IDLE":
                raise FireFault(f"cannot aim from state {self._state}")
            if time.monotonic() - self._armed_at > ARM_STALL_TIMEOUT_S:
                self._enter_fault("arm-idle timeout before aim began")
                raise FireFault("arm stalled too long before aiming")
            self._state = "AIMING"
        log.info("AIMING")

    def abort_aim(self, reason):
        """Settle timeout or confidence-recheck failure. Single-shot
        auto-disarm is the default in every path, so this fully disarms --
        it does not fall back to ARMED_IDLE."""
        with self._lock:
            self._line.set_low()
            self._state = "DISARMED"
            self._armed_at = None
        log.info("aim aborted -> DISARMED (%s)", reason)

    def trigger(self, fresh_confidence, dwell_s=MAX_DWELL_S):
        """
        Explicit per-shot trigger. Caller must have already armed, aimed,
        and waited out SERVO_SETTLE_S, and must pass a confidence obtained
        from a NEW capture + inference taken after the servo settled -- not
        the confidence from the detection that originally chose the aim
        point. This function re-validates the gate itself; it does not
        trust the caller's judgement that the gate passed.

        Always leaves the controller DISARMED on return, whether the shot
        fired or the gate failed.
        """
        with self._lock:
            if self._state != "AIMING":
                raise FireFault(f"cannot trigger from state {self._state}")
            if fresh_confidence < FIRE_CONF_GATE:
                self.abort_aim(
                    f"confidence re-check failed ({fresh_confidence:.2f} < {FIRE_CONF_GATE})"
                )
                return False
            self._state = "FIRING"

        # Everything below runs OUTSIDE the state lock on purpose: the
        # watchdog must be free to call _emergency_low() without waiting on
        # this thread for anything.
        deadline = dwell_s + WATCHDOG_MARGIN_S
        watchdog = threading.Timer(deadline, self._emergency_low, args=(f"watchdog at {deadline:.2f}s",))
        watchdog.daemon = True
        watchdog.start()
        try:
            self._line.set_high()
            log.info("FIRING pin high, dwell=%.3fs", dwell_s)
            time.sleep(dwell_s)
        except BaseException as exc:
            self._enter_fault(f"exception during fire: {exc}")
            watchdog.cancel()
            raise
        else:
            self._line.set_low()
            watchdog.cancel()

        with self._lock:
            self._state = "DISARMED"
            self._armed_at = None
        log.info("shot complete -> DISARMED")
        return True

    def close(self):
        self._emergency_low("controller close")
        self._line.close()
        # Explicit close already made this safe -- don't let the atexit
        # backstop fire again afterward and throw on an already-closed device.
        atexit.unregister(self._emergency_low)
