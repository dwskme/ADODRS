# ADODRS — Autonomous Driving Object Detection & Tracking System

End-to-end driving perception pipeline built on **Ultralytics YOLO11 / YOLOv8 / RT-DETR** and **BDD100K**, supporting custom training, **ByteTrack** multi-object video tracking, and automatic **CUDA / Apple Silicon MPS / CPU** acceleration.



## Demo

![train_batch0.jpg](results/train6/train_batch0.jpg)

![val_batch0_labels.jpg](results/train6/val_batch0_labels.jpg)

![train_batch1.jpg](results/train6/train_batch1.jpg)

![val_batch1_labels.jpg](results/train6/val_batch1_labels.jpg)

![train_batch2.jpg](results/train6/train_batch2.jpg)

![val_batch2_labels.jpg](results/train6/val_batch2_labels.jpg)

![labels.jpg](results/train6/labels.jpg)

![val_batch0_pred.jpg](results/train6/val_batch0_pred.jpg)

![val_batch1_labels.jpg](results/train6/val_batch1_labels.jpg)

![val_batch1_pred.jpg](results/train6/val_batch1_pred.jpg)

![val_batch2_labels.jpg](results/train6/val_batch2_labels.jpg)

![val_batch2_pred.jpg](results/train6/val_batch2_pred.jpg)

![labels_correlogram.jpg](results/train6/labels_correlogram.jpg)

![Video Tested.](results/output.gif)

---

## Features

- **Modern Detector Support**: Train or run inference with **YOLO11** (`yolo11n.pt`, `yolo11s.pt`), **YOLOv8**, or transformer-based **RT-DETR** (`rtdetr-l.pt`) via `--model`.
- **Multi-Object Tracking**: Built-in **ByteTrack** (`--track`) with persistent object IDs and live FPS telemetry overlay.
- **BDD100K Pipeline**: Includes `run.sh` dataset downloader and `annotation.py` converter from BDD100K JSON to YOLO format.
- **Cross-Platform Hardware**: Automatic `cuda` → `mps` (Apple Silicon) → `cpu` device selection.

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Download & Convert BDD100K Dataset

```bash
bash run.sh
python annotation.py
```

### 2. Train

```bash
python train.py --model yolo11n.pt --data datasets/coco_splitted/data.yaml --imgsz 640 --epochs 30 --batch 16
```

### 3. Run Video Detection & ByteTrack Tracking

```bash
python test.py --input sample.mp4 --output results/tracked.mp4 --model yolo11n.pt --track
```

---

## Planned Improvements

- Export trained weights to **ONNX / TensorRT (FP16)** for edge deployment.
- Add automated mAP evaluation & per-class confusion matrix reporting on BDD100K val split.
- Integrate lane segmentation (see [dwskme/ROSBOT](https://github.com/dwskme/ROSBOT)) for unified driving perception.

## License

MIT — see [LICENSE](LICENSE).
