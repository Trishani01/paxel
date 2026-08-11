# Orchard Laser Weeder — Bench MVP

## Context
Autonomous laser weeding for orchards. Bench stage: proving detect → aim → fire
on a stationary rig. Pi 5 + Camera Module 3 + PCA9685 + MG996R pan-tilt.
Production target is Jetson Orin Nano + Pixhawk — Pi is bench only.

## Hard constraints — do not change without asking
- HFOV = 16.4°, VFOV = 9.2°. Empirically calibrated at 1280x720 capture only.
  Different capture resolution = different sensor mode = different crop.
- Pan sign is INVERTED: increasing pan angle moves view LEFT.
- TILT_CENTER=80 and the "35deg bomber mount" numbers below are from the
  OLD rig (original MG996R tilt servo, original mount geometry) and are
  superseded as of 2026-07-30 -- see the next bullet. Left here for
  history only; do not use 80 as TILT_CENTER on the current hardware.
- 2026-07-30 hardware change: the original MG996R tilt servo failed
  (stripped/damaged during earlier stall-and-snap testing, confirmed by
  cracking noises and play under manual rotation) and was replaced with a
  25kg-rated servo. The emitter's mount was also reworked to sit closer to
  the tilt pivot (shorter cantilever, less torque demand). Channel
  assignment changed with the new servo: **tilt is now PCA9685 channel 0,
  pan is channel 1** (inverted from the original PAN,TILT=0,1). This is
  fixed in aim.py, detect_and_aim.py, and measure_settle.py -- if a new
  script touches the servos directly, do not assume channel 0 is pan.
  TILT_CENTER, the bracket angle, and SERVO_SETTLE_S all need
  re-measuring on this hardware before being trusted again.
- 2026-07-31: TILT_CENTER=125 confirmed (spirit level, held+measured, not
  gravity-dropped). Direction: INCREASING tilt = toward level/up,
  DECREASING = toward ground. 90 (straight down) and 45 (hit the mounting
  plate) are both confirmed unsafe. Nozzle-to-floor clearance at current
  bench height: 1.25cm.
- 2026-08-07: HARD LIMIT lowered 115->100, then raised back to 105, both per
  explicit operator instruction (rig relocated, weeds now scanned at
  closer/lower angles). 115 was reached via careful incremental hand-held
  testing on 2026-07-31; 105-115 was NOT re-verified the same way -- this
  was the operator's direct call throughout, made with awareness of the
  prior servo failure history in this range (original MG996R stripped
  after being pushed into unverified territory).
- 2026-08-10: New physical setup/rig placement -- HARD LIMIT changed to 90,
  per explicit operator instruction. The 105/115 numbers above are from the
  prior setup's geometry and no longer apply here; TILT_CENTER=125 (the
  "level" reference) is also from the old setup and likely needs
  re-checking against this one.
- 2026-08-11: HARD LIMIT lowered again to 85, per explicit operator
  instruction after moving the rig in close to the weed (targets now
  compute to ~99 tilt rather than ~120, so 90 left little headroom).
  Never pass under 85.
- 2026-08-11: HARD LIMIT raised to 95 per explicit operator instruction.
  Targets were computing to exactly 85 (i.e. clamped) and then not being
  visible there. REVERTED same day back to 85: the target was only
  detectable during the tilt=85 sweep (at 85 the camera looks low enough
  to bring the ground into its narrow visible strip), so a 95 floor
  deleted the only angle that could see it. Never pass under 85.
- 2026-08-10: Platform is inclined ~15deg, lifted on the laser side. Note
  this makes TILT_CENTER=125 ("level", measured on the old flat mounting)
  no longer a true horizontal reference on this rig.
- 2026-08-10: Laser focal point is sub-1cm (focal point sits at the nozzle
  tip; body edge to tip measured at exactly 38mm). Working distance CANNOT
  be pushed out without new focusing optics, so this machine is locked into
  a near-contact firing regime. Consequence: open-loop parallax correction
  is atan(offset/range) and therefore hypersensitive at ~1cm range -- a 1mm
  error in a hand-measured offset swings aim by several degrees, and every
  remount invalidates the constants. This is why alignment moved to
  closed-loop beam-spot feedback (spot_align_fire.py) rather than more
  constant-fitting.
- 2026-08-11 HARD RULE: never fire with nozzle-to-target distance above
  1.4cm. Beyond that the beam is too far past the sub-1cm focal point and
  power density drops off. NOTE this is NOT achievable by changing tilt --
  for a weed at a fixed spot the aim angle is whatever points at it, and the
  slant range is sqrt(height^2 + horizontal_offset^2). Shortening it requires
  physically lowering or advancing the rig. Nothing in the code currently
  measures range, so this rule cannot be enforced in software yet; the pilot
  beam could serve as a rangefinder (its pixel position shifts with distance,
  since camera and beam are not coaxial) -- that is the way to automate it.
- 2026-08-11: CLEAN THE OUTPUT LENS REGULARLY. Firing at 1-2cm standoff puts
  the lens centimetres from burning plant matter, and soot builds up fast
  enough to gut output within a single session. Measured the same shot before
  and after a clean: blue peak 95 -> 255 (saturated), pixels above threshold
  3,863 -> 769,510. It presents as "the laser has gone weak" and is easily
  mistaken for diode degradation or a power problem. Check the lens FIRST.
  Quick check: fire 2s at a fixed angle and compare the blue-channel peak
  against a known-good reading (see the measurement snippet used in this
  session, or spot_probe.py).
- 2026-08-11 OPEN ITEM: cutting effectiveness has not returned to the level
  seen in the early 24V runs, even after cleaning the lens and with 24V still
  applied, at 1cm standoff. So lens fouling was a large factor but is NOT the
  whole story. Candidates to test, cheapest first: (a) THERMAL -- the early
  strong runs were from a cold module, and diodes lose output as they heat, so
  compare blue peak on a first shot from cold against one after sustained
  firing; (b) cumulative diode degradation, which would be permanent and show
  as a lower cold-start peak than earlier sessions; (c) focus, since the focal
  point is sub-1cm and small standoff changes matter a lot; (d) supply sag
  under sustained load. The blue-peak measurement is the instrument for all of
  these -- always compare like-for-like (same angle, same surface).
- Servo limits: PAN 5–175, TILT 15–175. Exceeding these stalls the servos.
- Laser is Class 4. Fire-control code may be written and tested cold, but
  never assume the emitter is live.
- Fire line is BCM18 / physical pin 12 (signal) + pin 14 (GND), wired to the
  LASER TREE P-DA-01 driver's "input D". As of 2026-07-29, the Pi's
  `/boot/firmware/config.txt` has `gpio=18=op,dl` under `[all]` (backed up
  as `config.txt.bak-20260729`), which drives GPIO18 low in firmware at
  boot, before Python runs -- confirmed via `pinctrl get 18` showing
  `op dl pd | lo` immediately after reboot. This is a system-level fix on
  this specific Pi, not tracked in the repo -- re-apply if the SD
  card/OS is ever reflashed.

## Working style
- Plan before executing anything non-trivial. Show me the approach first.
- State assumptions explicitly rather than filling gaps silently.
- Small commits with clear messages.
- If a change touches calibration constants or fire-control logic, stop and ask.

## Environment
- Venv at ~/orchard/venv (activate before running anything)
- Weights: test_images/best.pt (train-6)
- Main script : detect_and_aim.py
