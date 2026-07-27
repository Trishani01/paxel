from adafruit_servokit import ServoKit
from ultralytics import YOLO
import subprocess, time
import cv2

# --- config ---
MODEL = "test_images/best.pt"
FRAME = "/home/pi/orchard/frame.jpg"
CONF = 0.25          # fire-confidence threshold
LOW_BIAS = 0.8       # aim toward crown, not box center

PAN, TILT = 0, 1
PAN_MIN, PAN_MAX = 5, 175
TILT_MIN, TILT_MAX = 15, 175
PAN_CENTER, TILT_CENTER = 90, 90
HFOV, VFOV = 16.4, 9.2

kit = ServoKit(channels=16)
model = YOLO(MODEL)

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def capture():
    subprocess.run([
        "rpicam-jpeg", "-o", FRAME, "-t", "1500", "--width", "1280", "--height", "720", "-n"
    ], check=True, capture_output=True)
    return cv2.imread(FRAME)

def pixel_to_angles(x, y, w, h):
    pan  = PAN_CENTER  - ((x - w/2) / w) * HFOV
    tilt = TILT_CENTER - ((y - h/2) / h) * VFOV
    return clamp(pan, PAN_MIN, PAN_MAX), clamp(tilt, TILT_MIN, TILT_MAX)

def main():
    kit.servo[PAN].angle = PAN_CENTER
    kit.servo[TILT].angle = TILT_CENTER
    time.sleep(1)

    img = capture()
    h, w = img.shape[:2]
    print(f"frame {w}x{h}")

    results = model(img, imgsz=640, conf=CONF, verbose=False)
    results[0].save(filename="/home/pi/orchard/frame_annotated.jpg")
    boxes = results[0].boxes

    if len(boxes) == 0:
        print("no detections")
        return

    # highest-confidence detection
    best = max(boxes, key=lambda b: float(b.conf[0]))
    x1, y1, x2, y2 = [float(v) for v in best.xyxy[0]]
    conf = float(best.conf[0])

    target_x = (x1 + x2) / 2
    target_y = y1 + LOW_BIAS * (y2 - y1)   # bias low toward crown

    pan, tilt = pixel_to_angles(target_x, target_y, w, h)
    print(f"conf={conf:.2f} box=({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})")
    print(f"aim point=({target_x:.0f},{target_y:.0f}) -> pan={pan:.1f} tilt={tilt:.1f}")

    kit.servo[PAN].angle = pan
    kit.servo[TILT].angle = tilt
    time.sleep(1)
    print("aimed")

if __name__ == "__main__":
    main()
