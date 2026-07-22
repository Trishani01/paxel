from pathlib import Path
SRC = Path("/Users/teymurrishani/Desktop/Labeled_2")
lbl_dir = SRC/"labels"; img_dir = SRC/"images"
removed = 0
for lbl in list(lbl_dir.glob("*.txt")):
    text = lbl.read_text().strip()
    drop = (text == "")
    if not drop:
        for line in text.splitlines():
            coords = [float(p) for p in line.split()[1:]]
            if any(c < 0 or c > 1 for c in coords): drop = True; break
    if drop:
        for ext in [".jpg",".jpeg",".png",".JPG",".JPEG",".PNG"]:
            img = img_dir/(lbl.stem+ext)
            if img.exists(): img.unlink()
        lbl.unlink(); removed += 1
print(f"source: removed {removed}, now {len(list(lbl_dir.glob('*.txt')))} labels")
