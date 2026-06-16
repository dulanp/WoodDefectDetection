from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolov8s.pt")

    model.train(
        data="data/processed/wood/dataset.yaml",
        epochs=150,
        imgsz=640,
        batch=8,
        project="runs",
        name="wood_defects_v3",
        pretrained=True,
        patience=30,
        val=True,
        augment=True,
        degrees=10,
        fliplr=0.5,
        flipud=0.2,
        mosaic=1.0,
        mixup=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        workers=0,
        device="cpu",
    )