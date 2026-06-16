import cv2
import numpy as np
import os
from pathlib import Path
import shutil
import random

DEFECT_CLASSES = ["scratch", "color", "hole", "liquid", "combined"]
random.seed(42)

def mask_to_yolo_bbox(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    h, w = mask.shape
    for cnt in contours:
        if cv2.contourArea(cnt) < 50:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        cx = (x + bw / 2) / w
        cy = (y + bh / 2) / h
        bboxes.append((cx, cy, bw / w, bh / h))
    return bboxes

def convert_mvtec_wood(mvtec_root, output_dir):
    mvtec_root = Path(mvtec_root)
    output_dir = Path(output_dir)

    for split in ["train", "val"]:
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    total_train = 0
    total_val = 0

    for class_idx, defect in enumerate(DEFECT_CLASSES):
        img_dir = mvtec_root / "test" / defect
        mask_dir = mvtec_root / "ground_truth" / defect

        if not img_dir.exists():
            print(f"WARNING: {img_dir} not found, skipping")
            continue

        images = sorted(img_dir.glob("*.png"))
        random.shuffle(images)

        # 80/20 train/val split
        split_idx = max(1, int(len(images) * 0.8))
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]

        print(f"{defect}: {len(train_imgs)} train, {len(val_imgs)} val")

        for split, imgs in [("train", train_imgs), ("val", val_imgs)]:
            for img_path in imgs:
                mask_path = mask_dir / img_path.name.replace(".png", "_mask.png")
                if not mask_path.exists():
                    continue

                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    continue

                _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                bboxes = mask_to_yolo_bbox(binary)
                if not bboxes:
                    continue

                out_name = f"{defect}_{img_path.name}"

                shutil.copy(str(img_path),
                            str(output_dir / split / "images" / out_name))

                lbl_path = output_dir / split / "labels" / out_name.replace(".png", ".txt")
                with open(lbl_path, "w") as f:
                    for cx, cy, bw, bh in bboxes:
                        f.write(f"{class_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

                if split == "train":
                    total_train += 1
                else:
                    total_val += 1

    print(f"\nDone: {total_train} train, {total_val} val defect images")

    yaml_content = f"""path: {output_dir.resolve()}
train: train/images
val: val/images
nc: {len(DEFECT_CLASSES)}
names: {DEFECT_CLASSES}
"""
    with open(output_dir / "dataset.yaml", "w") as f:
        f.write(yaml_content)
    print("dataset.yaml written")

convert_mvtec_wood("data/raw/wood", "data/processed/wood")