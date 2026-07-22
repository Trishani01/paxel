import random, shutil
from pathlib import Path

random.seed(42)  # fixed seed = same val set every run

SRC    = Path("/Users/teymurrishani/Desktop/Labeled_2")
LABELS = SRC / "labels"
IMAGES = SRC / "images"
DEST   = Path("/Users/teymurrishani/Downloads/yolo_dataset2")

for sub in ["images/train","images/val","labels/train","labels/val"]:
    (DEST/sub).mkdir(parents=True, exist_ok=True)

pairs = []
for lbl in LABELS.glob("*.txt"):
    img = None
    for ext in [".jpg",".jpeg",".png",".JPG",".JPEG",".PNG"]:
        cand = IMAGES/(lbl.stem+ext)
        if cand.exists():
            img = cand; break
    if img: pairs.append((img, lbl))
    else: print("NO IMAGE FOR:", lbl.name)

random.shuffle(pairs)
n_val = max(1, int(len(pairs)*0.2))
val, train = pairs[:n_val], pairs[n_val:]

for img,lbl in train:
    shutil.copy(img, DEST/"images/train"/img.name)
    shutil.copy(lbl, DEST/"labels/train"/lbl.name)
for img,lbl in val:
    shutil.copy(img, DEST/"images/val"/img.name)
    shutil.copy(lbl, DEST/"labels/val"/lbl.name)

print(f"total {len(pairs)}  train {len(train)}  val {len(val)}")
