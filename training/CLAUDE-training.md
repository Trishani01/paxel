# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A YOLOv8 (Ultralytics) object-detection project for identifying "weed" (single class) in orchard images, presumably to guide a laser weeding mechanism. This is a loose collection of standalone data-prep scripts plus training/inference artifacts — not a packaged application. There is no test suite, build system, or `requirements.txt`; dependencies live only in the local `venv/`.

## Environment

Dependencies are installed in `venv/` (Python 3.11). Activate before running any script:

```bash
source venv/bin/activate
```

Key installed versions: `ultralytics==8.4.51`, `torch==2.12.0`, `opencv-python==4.13.0.92`, `pillow==12.2.0`. Training/inference in this repo runs on CPU (`device: cpu` in `runs/detect/*/args.yaml`).

## Data pipeline (order matters)

Scripts operate on absolute paths **outside this repo**, on the user's local machine — they are not portable and will not work as-is on another machine or checkout. When editing them, preserve this hardcoded-path style rather than introducing config abstraction; it matches how the rest of the pipeline works.

1. `fix_images.py` — takes raw photos from `~/Desktop/Labeling pics`, strips EXIF and bakes in rotation, writes RGB JPEGs to `~/Desktop/output`. Run before handing images to a labeling tool (e.g. Label Studio) since EXIF-based rotation otherwise causes wrong bounding boxes.
2. Images get labeled externally (Label Studio — see `dataset/notes.json` contributor field) into YOLO format at `~/Desktop/Labeled_2/{images,labels}`.
3. `clean_source.py` — scans `~/Desktop/Labeled_2`, deletes any image+label pair whose label file is empty or has any bbox coordinate outside `[0,1]`.
4. `split.py` — splits `~/Desktop/Labeled_2` pairs 80/20 (train/val, `random.seed(42)` for a reproducible val set) and copies them into `~/Downloads/yolo_dataset2/{images,labels}/{train,val}`, which is the actual YOLO dataset root.
5. `clean.py` — re-runs the same empty/out-of-bounds filter directly on the split dataset at `~/Downloads/yolo_dataset2` (belt-and-suspenders cleanup after copying).
6. `data.yaml` at repo root points `path:` at `~/Downloads/yolo_dataset2` with `nc: 1`, `names: ["weed"]` — this is the dataset config passed to YOLO training.

## Training / inference

No training script is checked in; training was invoked via the `ultralytics` CLI, e.g.:

```bash
yolo detect train data=data.yaml model=yolov8n.pt epochs=50 imgsz=640 batch=16
```

Each run writes to `runs/detect/train-N/` (weights in `weights/best.pt` and `weights/last.pt`, plus curves/plots/`results.csv`/`args.yaml` recording exact hyperparameters used). Inference runs write to `runs/detect/predict-N/`. The most recent trained weights are `runs/detect/train-6/weights/best.pt`.

**Important:** `test_camera.py` loads the stock pretrained `yolov8n.pt` (COCO's 80 classes), *not* the trained weed-detection weights — it's only a smoke test that the camera and Ultralytics pipeline work, not a demo of the actual weed model. To test the real trained model, point a script at `runs/detect/train-6/weights/best.pt` instead.

## Dataset layout

`dataset/` in the repo root is a separate, checked-in single-class YOLO dataset (`images/`, `labels/`, `classes.txt` containing `weed`, `labels.cache`, `notes.json`) — distinct from the `~/Downloads/yolo_dataset2` working dataset the pipeline scripts above produce. Don't assume the two are kept in sync automatically.
