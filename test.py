"""Run ADODRS video inference with optional ByteTrack multi-object tracking and FPS overlay."""

import argparse
import time
from pathlib import Path
import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ADODRS detection/tracking on a driving video.")
    parser.add_argument("--input", type=Path, required=True, help="Input video path")
    parser.add_argument("--output", type=Path, default=Path("results/output.mp4"), help="Output video path")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Model weights path or Ultralytics model name")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--track", action="store_true", help="Enable ByteTrack multi-object tracking")
    return parser.parse_args()


def process_video(input_path: Path, output_path: Path, model_path: str, conf: float, track: bool) -> None:
    model = YOLO(model_path)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            t0 = time.perf_counter()
            if track:
                results = model.track(frame, conf=conf, persist=True, tracker="bytetrack.yaml", verbose=False)
            else:
                results = model(frame, conf=conf, verbose=False)
            annotated = results[0].plot()
            dt = max(time.perf_counter() - t0, 1e-6)
            cv2.putText(annotated, f"FPS: {1.0 / dt:.1f}", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            out.write(annotated)
    finally:
        cap.release()
        out.release()
    print(f"Saved annotated video to {output_path}")


def main() -> None:
    args = parse_args()
    process_video(args.input, args.output, args.model, args.conf, args.track)


if __name__ == "__main__":
    main()
