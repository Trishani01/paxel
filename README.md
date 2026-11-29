# Arc Weeder

An autonomous orchard laser weeder, at the bench stage. A Raspberry Pi 5 aims a diode laser at weeds with a pan-tilt mount, then fires.

Demo video: [watch on YouTube](https://youtube.com/shorts/E3mCsvg0u7M)

## Hardware

- Raspberry Pi 5
- Camera Module 3, capturing at 1280×720 with focus fixed at 3.0 dioptres
- PCA9685 servo driver
- Pan-tilt servos: tilt on PCA9685 channel 0 (a 25 kg servo, after the original MG996R failed), pan on channel 1 (270° actuation range)
- Class 4 laser on BCM18 (physical pin 12), driven through a LASER TREE P-DA-01

The production target is a Jetson Orin Nano with a Pixhawk. The Pi is for the bench only.

## How it works

`rig/auto_weed.py` is the full chain:

1. **Survey.** Park the emitter at two pan angles and find plant crowns in each frame, then merge them so a weed hidden under the emitter in one view is still seen in the other.
2. **Aim.** A lookup map, built by `burn_calibrate.py` from measured char marks, turns each crown pixel into a pan/tilt angle. Crowns outside the calibrated region are skipped, not extrapolated.
3. **Verify.** Fire a short pulse, park the emitter out of the way, photograph the char, and measure how far it landed from the crown.
4. **Correct.** Convert that pixel error into an angle correction using the gradient of the fitted map, then re-aim.
5. **Kill.** Fire the full dwell at the corrected angles, in bursts. The first burst clears a covering leaf so the next one can reach the crown. A single long dwell just cooks the leaf in the way.

Every emission goes through `fire_control.py`: arm, a confidence gate, an independent watchdog, and a pin-low guarantee on SIGINT, SIGTERM, SIGHUP, exceptions, and process exit.

## Repo layout

- `rig/` — the core pipeline
- `rig/experiments/` — one-off test and calibration scripts
- `training/` — data-prep scripts for the YOLOv8 weed detector
- `weights/best.pt` — trained YOLOv8 weights, used by `detect_and_aim.py`
- `docs/HARDWARE_NOTES.md` — calibration constants, servo limits, and hardware history

`auto_weed.py` finds crowns with `crown_detect.py` (excess-green segmentation plus a distance transform), not the YOLO model. The YOLO weights were trained on an earlier oblique camera view and do not transfer well to the overhead mast.

## How to run

These scripts expect the bench hardware (Pi, camera, servos, fire line). Run them from `rig/` on the Pi.

Survey, aim, verify, and kill:

```bash
python3 auto_weed.py                  # default: 10s dwell, 2 bursts, 1s verify pulse
python3 auto_weed.py --no-fire        # survey and report angles, emit nothing
python3 auto_weed.py --dwell 10 --bursts 2 --verify 1
```

Build or inspect the burn-mark calibration map (needed before `auto_weed.py`):

```bash
python3 burn_calibrate.py             # default pan/tilt grid, 1s pulses
python3 burn_calibrate.py --dry-run
python3 burn_lookup.py                # print leave-one-out error of the saved map
```

Filmed demo, using the recorded positions in `targets.json` rather than live detection:

```bash
python3 demo_run.py                   # 10s scan, then 15s dwell on each target
python3 demo_run.py --dry-run --scan-seconds 10 --dwell 15
```

Manual jogging and target recording:

```bash
python3 jog.py 70 110                 # move to pan=70 tilt=110
python3 jog.py 70                     # pan only, hold current tilt
python3 jog.py --tilt 105             # tilt only
python3 jog.py --save 1               # record the current position as target 1
python3 jog.py --list
python3 jog.py --clear
```

Older detect-and-aim path, which uses `weights/best.pt`:

```bash
python3 detect_and_aim.py --dry-run
python3 detect_and_aim.py --auto --confirm-auto --shots 10
```

`aim.py` is a short open-loop servo sweep used to check the mount. Its pan limits (5–165) are stale; the pipeline uses the limits in `detect_and_aim.py` (8–250 on the 270° scale).

`training/` scripts prepare labelled images for YOLO. They use hardcoded local paths and are not portable. Training itself was run with the Ultralytics CLI, for example:

```bash
yolo detect train data=training/data.yaml model=yolov8n.pt epochs=50 imgsz=640 batch=16
```

## Status

Bench only, on a stationary rig. The pipeline can detect weeds, queue them, and kill them in sequence. It is slow — worst-case servo settle is 6.9 seconds, on top of verify pulses and burst dwells — and it is not on a moving base. Next step is moving the same detect-aim-fire loop onto a Jetson Orin Nano with a Pixhawk.
