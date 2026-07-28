# Orchard Laser Weeder — Bench MVP

## Context
Autonomous laser weeding for orchards. Bench stage: proving detect → aim → fire
on a stationary rig. Pi 5 + Camera Module 3 + PCA9685 + MG996R pan-tilt.
Production target is Jetson Orin Nano + Pixhawk — Pi is bench only.

## Hard constraints — do not change without asking
- HFOV = 16.4°, VFOV = 9.2°. Empirically calibrated at 1280x720 capture only.
  Different capture resolution = different sensor mode = different crop.
- Pan sign is INVERTED: increasing pan angle moves view LEFT.
- TILT_CENTER is 80, not 90. The laser emitter's weight sags the tilt
  bracket ~10deg off the nominal mechanical center; 80 is the true resting
  center under the actual mounted load (confirmed 2026-07-29, horn/spline
  checked and properly seated -- this is bracket deflection, not a
  mechanical fault). MG996R also stalled once trying to lift this load
  from a low tilt angle during testing -- it lacks torque margin somewhere
  in the tilt range under the emitter's weight; treat full-range tilt
  moves as a known risk until that's addressed (stronger servo, spring/
  counterweight assist, or a range limit), not just a settled fact.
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
