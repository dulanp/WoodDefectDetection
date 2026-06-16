# Wood Defect Detection

Real-time surface defect detection for wood using YOLOv8, trained on the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) Wood dataset.

I created it using an education license to the MVTec Database, so not for professional shit.

## Defect classes

| Class    | Description           |
| -------- | --------------------- |
| scratch  | Surface scratches     |
| color    | Colour anomalies      |
| hole     | Holes or pits         |
| liquid   | Liquid contamination  |
| combined | Multiple defect types |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

I created this project because I'm an industrial engineering student at the University of Toronto, and this was a test project, intended to be used on a production line to detect manufacturing defects.

### Streamlit app (upload or live camera)

```bash
streamlit run app.py
```

Upload an image or switch to the **Live Camera** tab to run detection on your webcam in real time.

### CLI detection on a single image

```bash
python src/detect.py path/to/image.png
```

A `*_result.png` with bounding boxes is saved to the current directory.

## Training from scratch

**1. Prepare the dataset**

Download the MVTec Wood dataset and place it at `data/raw/wood/`, then run:

```bash
python src/prepare_dataset.py
```

This converts segmentation masks to YOLO bounding boxes and writes `data/processed/wood/dataset.yaml`.

**2. Train**

```bash
python src/train.py
```

Trains `yolov8s` for 150 epochs. Weights are saved under `runs/`.

**3. Point the app at your weights**

```bash
WEIGHTS=runs/detect/wood_defects_v1/weights/best.pt streamlit run app.py
```

## Project structure

```
├── app.py                  # Streamlit web app (upload + live camera)
├── src/
│   ├── prepare_dataset.py  # MVTec → YOLO format conversion
│   ├── train.py            # YOLOv8 training script
│   └── detect.py           # CLI inference script
└── requirements.txt
```
