"""
Find weeds and their CROWNS from the overhead camera. No model, no training.

Why not YOLO here (measured 2026-08-14): the train-6 weights were trained on
the old oblique side-view rig. From the new overhead mast the same plants
score ~0.0-0.5 and often nothing at all -- a different viewpoint is a
different visual domain. Retraining needs labelled top-down data we don't
have, and YOLO never located crowns anyway, only boxes.

Classical segmentation is strictly better for this setup: green plants on
bare soil are trivially separable, and the crown falls out of the geometry
for free.

Pipeline, each step chosen against a failure seen on the real rig:

  1. EXCESS GREEN (2G-R-B)/(R+G+B) with Otsu. Normalising by total intensity
     makes it robust to the sunlit/shadowed patches that broke a fixed HSV
     threshold -- HSV fragmented the big rosette into pieces and put its
     "crown" on a side leaf.
  2. GREEN DOMINANCE (G > R+14 and G > B+14). Excess green alone fires on the
     yellow servo wiring, which has high green AND high red. Foliage is green-
     dominant; yellow is not.
  3. CLOSE with a large kernel to merge separated leaves into one plant, so a
     rosette is a single blob rather than several.
  4. DISTANCE TRANSFORM, take the maximum. The point deepest inside the leaf
     mass IS the crown of a rosette. This is what YOLO could not give us.
  5. INRADIUS FILTER. That distance-transform peak doubles as a size measure:
     real rosettes measured 79px and 38px, while a single leaf and a green
     wire measured 27px and 25px. Thresholding it rejects thin things without
     any hand-tuned shape heuristics.

Everything works in PIXELS. No mm/px, no FOV, no boresight -- the ring
calibration maps pixels to servo angles by observation, so this never needs
to know a physical dimension.
"""
import cv2
import numpy as np

# Green dominance margins (step 2). Raise if coloured hardware still leaks in.
GREEN_OVER_RED = 14
GREEN_OVER_BLUE = 14

# Merge kernel (step 3). Large enough to bridge the gaps between leaves of one
# rosette, small enough not to fuse two adjacent plants.
CLOSE_KERNEL = 25
OPEN_KERNEL = 5

MIN_AREA_PX = 6000      # ignore specks
MIN_INRADIUS_PX = 35    # ~8mm crown radius at this camera height; rejects
                        # leaves and wires (measured 25-27) while keeping
                        # genuine rosettes (measured 38-79)


def vegetation_mask(img):
    """Binary mask of green foliage. See module docstring for why both tests
    are needed rather than either alone."""
    b, g, r = [img[:, :, i].astype(np.float32) for i in range(3)]
    total = b + g + r + 1e-6
    exg = np.clip(((2 * g - r - b) / total + 0.5) * 255, 0, 255).astype(np.uint8)
    _, m_exg = cv2.threshold(exg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    m_dom = ((g > r + GREEN_OVER_RED) & (g > b + GREEN_OVER_BLUE)).astype(np.uint8) * 255

    mask = cv2.bitwise_and(m_exg, m_dom)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((OPEN_KERNEL,) * 2, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((CLOSE_KERNEL,) * 2, np.uint8))
    return mask


def find_crowns(img, min_area=MIN_AREA_PX, min_inradius=MIN_INRADIUS_PX):
    """Returns a list of dicts sorted largest-first:
        {crown: (x, y), inradius: px, area: px, bbox: (x, y, w, h)}
    `crown` is the point to aim at."""
    mask = vegetation_mask(img)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp = (labels == i).astype(np.uint8)
        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        _, inradius, _, peak = cv2.minMaxLoc(dist)
        if inradius < min_inradius:
            continue
        out.append({
            "crown": (int(peak[0]), int(peak[1])),
            "inradius": float(inradius),
            "area": area,
            "bbox": (int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])),
        })
    out.sort(key=lambda d: -d["area"])
    return out


def annotate(img, crowns):
    """Draw detections for review or for filming the demo."""
    vis = img.copy()
    for i, c in enumerate(crowns, start=1):
        x, y, w, h = c["bbox"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.circle(vis, c["crown"], 14, (0, 0, 255), 3)
        cv2.circle(vis, c["crown"], 2, (0, 0, 255), -1)
        cv2.putText(vis, f"{i}", (x, max(y - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return vis
