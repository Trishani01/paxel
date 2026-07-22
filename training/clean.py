from pathlib import Path

DEST = Path("/Users/teymurrishani/Downloads/yolo_dataset2")
removed_empty = 0
removed_oob = 0

for split in ["train","val"]:
    lbl_dir = DEST/"labels"/split
    img_dir = DEST/"images"/split
    for lbl in list(lbl_dir.glob("*.txt")):
        text = lbl.read_text().strip()
        # drop empties
        if text == "":
            drop = True
            reason = "empty"
        else:
            # drop if any coord out of [0,1]
            drop = False
            for line in text.splitlines():
                parts = line.split()
                coords = [float(p) for p in parts[1:]]
                if any(c < 0 or c > 1 for c in coords):
                    drop = True; reason = "out-of-bounds"; break
        if drop:
            # find + remove matching image
            for ext in [".jpg",".jpeg",".png",".JPG",".JPEG",".PNG"]:
                img = img_dir/(lbl.stem+ext)
                if img.exists(): img.unlink()
            lbl.unlink()
            if reason == "empty": removed_empty += 1
            else: removed_oob += 1

print(f"removed {removed_empty} empty, {removed_oob} out-of-bounds")

# recount
for split in ["train","val"]:
    n = len(list((DEST/"images"/split).glob("*")))
    print(f"{split}: {n} images")
