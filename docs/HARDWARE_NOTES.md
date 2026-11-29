# Hardware notes

Bench rig notes and the constants the code actually uses. Historical values
are kept so it is clear what was superseded, and why.

## Current hardware

- Raspberry Pi 5, Camera Module 3, PCA9685, pan-tilt servos, Class 4 laser.
- Production target: Jetson Orin Nano + Pixhawk. The Pi is bench only.
- Capture is 1280×720 through `rpicam-jpeg`. A different resolution is a
  different sensor mode and a different crop, so FOV numbers do not carry
  across.
- Focus is fixed at 3.0 dioptres. Autofocus locked onto the emitter body
  rather than the soil; at 3.0 dpt, soil-region sharpness went from 50
  (autofocus) to 444, and detections that had been failing came back.
- PCA9685 channel assignment, set 2026-07-30: tilt is channel 0, pan is
  channel 1. Do not assume channel 0 is pan.
- Pan is a 270° servo (`actuation_range = 270` as of 2026-08-26). Tilt is
  left at the library default of 180. Raising pan from 180 to 270 rescales
  every pan angle by 1.5; values recorded before that change point somewhere
  else now.
- Fire line: BCM18 / physical pin 12 (signal) + pin 14 (GND), wired to the
  LASER TREE P-DA-01 driver's "input D".
- On this Pi, `/boot/firmware/config.txt` has `gpio=18=op,dl` under `[all]`
  (backed up as `config.txt.bak-20260729`), so GPIO18 is driven low in
  firmware at boot, before Python runs. That is a system-level fix on this
  board, not tracked in the repo — re-apply it if the SD card or OS is
  reflashed.

## Constants in the pipeline (`detect_and_aim.py` / `fire_control.py`)

These are the values the core scripts use today:

- `PAN, TILT = 1, 0`
- `PAN_MIN, PAN_MAX = 8, 250` (270° scale; 250 leaves margin before the
  mechanical stop)
- `TILT_MIN, TILT_MAX = 85, 160`
- `PAN_CENTER, TILT_CENTER = 90, 145` — 145 is the practical search default
  at close range. 125 is the spirit-level "level" reference from an earlier
  setup.
- `HFOV = 66.0` degrees. `VFOV` is derived for the 16:9 crop:
  `2*atan(tan(HFOV/2) * 720/1280)`.
- Boresight (measured pixel where the beam lands, last re-measured
  2026-08-11): `(646, 198)`. Re-measure with `spot_probe.py` if the camera
  or emitter is remounted, or if working standoff changes materially —
  camera and beam are not coaxial, so the impact pixel shifts with range.
- `LENS_POSITION_DPT = 3.0`
- Fire pin: BCM18. `SERVO_SETTLE_S = 6.9` (worst confirmed settle 4.6 s on
  2026-07-31, plus 1.5× margin; the servos have no position feedback).
- `MAX_DWELL_S = 20.0`. Watchdog margin is 0.10 s past that.
- `FIRE_CONF_GATE = 0.15` (bench only). Distinct from `MODEL_CONF = 0.20`,
  the YOLO inference cutoff.

`aim.py` still has stale pan limits of 5–165 from the old 180° scale. Do
not copy those into new scripts.

## Pan sign and tilt direction

- Pan sign is inverted: increasing pan angle moves the view left.
- Increasing tilt is toward level / up; decreasing tilt is toward the ground.
- On the original bench geometry, tilt 90 was straight down and 45 hit the
  mounting plate, both confirmed unsafe. That warning does not describe the
  current close-range placement, where 85 is an intentional floor.

## Laser and standoff

- Focal point is sub-1 cm (at the nozzle tip; body edge to tip measured at
  38 mm). Working distance cannot be pushed out without new focusing optics,
  so the machine is locked into a near-contact firing regime. Open-loop
  parallax correction (`atan(offset/range)`) is hypersensitive at ~1 cm —
  a 1 mm error in a hand-measured offset swings aim by several degrees, and
  every remount invalidates those constants. That is why aiming moved to
  measured char marks and closed-loop correction rather than more
  constant-fitting.
- Do not fire with nozzle-to-target distance above 1.4 cm. Beyond that the
  beam is too far past the focal point and power density drops off. This
  cannot be fixed by changing tilt: for a weed at a fixed spot the aim angle
  is whatever points at it, and shortening the slant range means physically
  lowering or advancing the rig. Nothing in the code currently measures
  range, so this rule is not enforced in software.
- Clean the output lens regularly. Firing at 1–2 cm standoff puts the lens
  centimetres from burning plant matter, and soot builds up fast enough to
  gut output within a single session. A recorded before/after on the same
  shot: blue peak 95 → 255 (saturated), pixels above threshold 3,863 →
  769,510. It presents as "the laser has gone weak" and is easily mistaken
  for diode degradation or a power problem. Check the lens first. A quick
  check is to fire 2 s at a fixed angle and compare the blue-channel peak
  against a known-good reading (see `experiments/spot_probe.py`).
- After cleaning, cutting effectiveness still had not returned to the level
  seen in the early 24 V runs, at 1 cm standoff. Lens fouling was a large
  factor but not the whole story. Candidates, cheapest first: thermal
  (diodes lose output as they heat — compare a first shot from cold against
  one after sustained firing); cumulative diode degradation (lower
  cold-start peak than earlier sessions); focus (small standoff changes
  matter a lot); supply sag under sustained load. Compare like-for-like:
  same angle, same surface.
- The laser is Class 4. Fire-control code may be written and tested cold,
  but never assume the emitter is live. `burn_calibrate.py` caps pulses at
  1.5 s because 10 W can ignite dry paper, not merely char it.

## Hardware history

- Original tilt servo was an MG996R. It failed on 2026-07-30 (stripped /
  damaged during earlier stall-and-snap testing; cracking noises and play
  under manual rotation) and was replaced with a 25 kg-rated servo. The
  emitter mount was reworked to sit closer to the tilt pivot (shorter
  cantilever, less torque demand). Channel assignment flipped at the same
  time from pan=0, tilt=1 to tilt=0, pan=1.
- `TILT_CENTER=80` and the old "35° bomber mount" numbers are from that
  original MG996R geometry. Do not use 80 as `TILT_CENTER` on the current
  hardware.
- 2026-07-31: `TILT_CENTER=125` confirmed with a spirit level (held and
  measured, not gravity-dropped). Nozzle-to-floor clearance at the then
  bench height: 1.25 cm. Servo settle re-measured on the new 25 kg
  servo/mount over a narrow safe range of 115–160.
- Tilt hard-limit history, as the rig was moved: 115, then 100, then 105
  (2026-08-07, weeds scanned at closer/lower angles). 115 had been reached
  by incremental hand-held testing on 2026-07-31; 105–115 was not
  re-verified the same way. 2026-08-10: new placement, limit set to 90;
  the 105/115 numbers were from the prior geometry and no longer applied.
  2026-08-11: lowered to 85 after moving the rig in close (targets were
  computing to ~99 tilt rather than ~120, so 90 left little headroom).
  Raised to 95 the same day because targets were computing to exactly 85
  (clamped) and then not visible there; reverted to 85 the same day,
  because the target was only detectable during the tilt=85 sweep. Current
  floor is 85; never pass under it.
- 2026-08-10: platform inclined ~15°, lifted on the laser side. That makes
  `TILT_CENTER=125` ("level", measured on the old flat mounting) no longer
  a true horizontal reference.
- Older notes listed servo limits of pan 5–175 and tilt 15–175. Exceeding
  those stalled the servos on the old setup. Current pipeline limits are
  the PAN/TILT min/max values above.

## Aiming lessons

- The original `HFOV = 16.4°`, `VFOV = 9.2°` figures were wrong by about
  4×. The Camera Module 3 standard lens is ~66° horizontal, and that is
  what the code uses now. Every predicted servo move had come out 4× too
  small, which masqueraded as servo deadband, inflated empirical trims, and
  made closed loops overshoot.
- Three earlier aiming approaches failed, which is why `burn_calibrate.py`
  measures where the beam actually lands:
  1. A geometric model (FOV → boresight → parallax → standoff). Constants
     drifted and errors compounded.
  2. A PWM pilot beam. Blue light scatters on soil; repeated readings at a
     fixed servo position disagreed by 300–1100 px. Frequency matters: at
     1 kHz the driver cannot follow and the beam never appears; 100 Hz
     works. Duty must be low (~0.05); at 0.35 the beam floods ~95k pixels
     of diffuse blue and the centroid is meaningless.
  3. A physical marker on the barrel. Rigid and unambiguous, but invisible
     at firing tilt because the top face turns away from the camera
     (readable at tilt ≥ 135, not at 105–125).
- Pan and tilt separate cleanly. Pan sets direction and its mapping is
  tilt-independent. Tilt sets radius.
- Do not fit a circle to a shallow arc. One marker sweep gave a 1.1 px
  residual while placing the pan axis 1300 px outside the frame. A low
  residual is not evidence of a good fit when the arc is shallow. Use the
  pan→position table directly.
- The platform must be level to ~2°. Standoff varies around the ring by
  `2*r*sin(tilt)`; at r = 80 mm, a 5° platform tilt swings it 14 mm, the
  entire budget.
- Ground that is not level shifts the landing point by roughly 0.7 mm per
  1 mm of height error on this geometry. No static calibration can absorb
  that; the verify-and-correct pulse is what does.

## Detection

- The YOLOv8 weights in `weights/best.pt` were trained on the old oblique
  side-view rig (`train-6`). From the overhead mast the same plants scored
  ~0.0–0.5, and often nothing at all. `crown_detect.py` replaces that for
  `auto_weed.py`: excess-green plus green-dominance segmentation, then a
  distance transform whose maximum is the rosette crown.
- Training data-prep scripts in `training/` use hardcoded local paths and
  are not portable. Training was run with the Ultralytics CLI, not a
  checked-in training script.

## Fire-control safety

- `fire_control.py` keeps the physical line from staying high unattended.
  The pin is forced low on init, on the firing `finally` path, on SIGINT /
  SIGTERM / SIGHUP, on `atexit`, and by an independent watchdog timer.
- SIGHUP handling was added 2026-08-22 after a real gap: the rig is driven
  over SSH, and a dropped connection signals the process group. The link
  dropped four times in one session, at least once mid-dwell. Without a
  handler that path skipped the pin-low guarantee and left the line high
  with nobody attached. SIGTERM / SIGINT / SIGHUP are all verified to force
  the line low and halt (exit 143 / 130 / 129). Launching under `nohup`
  detaches from SIGHUP; the handler covers foreground runs.
- None of that covers SIGKILL, a power loss, a kernel panic, or a C-level
  segfault. The only real guarantee against those is a hardware pull-down
  at the driver's fire input, external to the Pi.
