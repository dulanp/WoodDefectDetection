import cv2
import os
import sys
from pathlib import Path
from ultralytics import YOLO

COLORS = {
    0: (255, 80, 80),    # scratch - red
    1: (80, 255, 80),    # color - green
    2: (80, 80, 255),    # hole - blue
    3: (255, 165, 0),    # liquid - orange
    4: (255, 80, 255),   # combined - purple
}

DEFAULT_WEIGHTS = os.environ.get("WEIGHTS", "runs/detect/runs/wood_defects_v3-6/weights/best.pt")

def detect(image_path, weights=DEFAULT_WEIGHTS, conf=0.4, iou=0.4):
    model = YOLO(weights)
    img = cv2.imread(image_path)

    if img is None:
        print(f"Could not read image: {image_path}")
        return

    results = model(img, conf=conf, iou=iou)[0]
    defects_found = len(results.boxes)

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf_score = float(box.conf[0])
        cls = int(box.cls[0])
        label = f"{model.names[cls]} {conf_score:.2f}"
        color = COLORS.get(cls, (200, 200, 200))

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    status = f"FAIL - {defects_found} defect(s) found" if defects_found > 0 else "PASS"
    color = (0, 0, 255) if defects_found > 0 else (0, 255, 0)
    cv2.putText(img, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    out_path = Path(image_path).stem + "_result.png"
    cv2.imwrite(out_path, img)
    print(f"{status} — saved to {out_path}")

if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else "test.png"
    detect(image_path)