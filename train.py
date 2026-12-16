"""Train YOLO11 / YOLOv8 / RT-DETR object detection models on BDD100K (YOLO format)."""

import argparse
from pathlib import Path
import torch
from ultralytics import YOLO


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ADODRS object detector on BDD100K.")
    parser.add_argument("--data", type=Path, default=Path("./datasets/coco_splitted/data.yaml"))
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="e.g. yolo11n.pt, yolo11s.pt, yolov8n.pt, rtdetr-l.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    parser.add_argument("--project", type=Path, default=Path("./results"))
    parser.add_argument("--name", type=str, default="train")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    args.project.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | Model: {args.model} | Data: {args.data}")

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        lr0=args.lr0,
        device=device,
        project=str(args.project),
        name=args.name,
        resume=args.resume,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
