#!/usr/bin/env python3
"""Extract ball detections from a video into MQ-shaped JSONL and an overlay video."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import sys
import time
from pathlib import Path


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an Ultralytics ball model on a selected video interval."
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("output/sample"))
    parser.add_argument("--camera-name", default="Goalpost-R")
    parser.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    parser.add_argument(
        "--duration", type=positive_float, default=60.0, help="duration in seconds"
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=1920)
    parser.add_argument(
        "--device", default="0", help="Ultralytics device, e.g. 0, 0,1, or cpu"
    )
    parser.add_argument(
        "--overlay-fps",
        type=positive_float,
        default=None,
        help="override output FPS; defaults to the source FPS",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="write JSONL and summary only; useful for full-video extraction",
    )
    args = parser.parse_args()
    if args.start < 0:
        parser.error("--start must be zero or greater")
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if not 0 <= args.iou <= 1:
        parser.error("--iou must be between 0 and 1")
    return args


def require_inputs(args: argparse.Namespace) -> None:
    for label, path in (("video", args.video), ("model", args.model)):
        if not path.is_file():
            raise SystemExit(f"{label} not found: {path}")


def main() -> int:
    args = parse_args()
    require_inputs(args)

    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "missing runtime dependency; install requirements-poc.txt in a virtualenv"
        ) from exc

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"failed to open video: {args.video}")

    source_fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if source_fps <= 0 or width <= 0 or height <= 0:
        raise SystemExit("video has invalid FPS or dimensions")

    first_frame = round(args.start * source_fps)
    requested_frames = round(args.duration * source_fps)
    last_frame_exclusive = min(first_frame + requested_frames, total_frames)
    if first_frame >= total_frames or first_frame >= last_frame_exclusive:
        raise SystemExit("selected interval is outside the video")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_dir / ".extract.lock"
    lock_file = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit(f"another extraction is already writing to {args.output_dir}") from exc
    lock_file.write(str(Path("/proc/self").resolve().name) + "\n")
    lock_file.flush()
    jsonl_path = args.output_dir / "detections.jsonl"
    overlay_path = args.output_dir / "overlay.mp4"
    summary_path = args.output_dir / "summary.json"

    output_fps = args.overlay_fps or source_fps
    writer = None
    if not args.no_overlay:
        writer = cv2.VideoWriter(
            str(overlay_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            output_fps,
            (width, height),
        )
        if not writer.isOpened():
            raise SystemExit(f"failed to create overlay video: {overlay_path}")

    model = YOLO(str(args.model))
    capture.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
    processed = detected_frames = detection_count = 0
    confidence_sum = 0.0
    started = time.monotonic()

    try:
        with jsonl_path.open("w", encoding="utf-8") as jsonl:
            for frame_no in range(first_frame, last_frame_exclusive):
                ok, frame = capture.read()
                if not ok:
                    print(f"warning: decode stopped at frame {frame_no}", file=sys.stderr)
                    break

                result = model.predict(
                    source=frame,
                    conf=args.conf,
                    iou=args.iou,
                    imgsz=args.imgsz,
                    device=args.device,
                    verbose=False,
                )[0]
                objects = []
                for box in result.boxes:
                    confidence = float(box.conf.item())
                    cx, cy, box_width, box_height = (
                        float(value) for value in box.xywh[0].tolist()
                    )
                    objects.append(
                        {
                            "role": "ball",
                            "bbox": {
                                "xywh_px": [
                                    round(cx, 3),
                                    round(cy, 3),
                                    round(box_width, 3),
                                    round(box_height, 3),
                                ]
                            },
                            "status": {"confidence": round(confidence, 6)},
                        }
                    )

                    left = round(cx - box_width / 2)
                    top = round(cy - box_height / 2)
                    right = round(cx + box_width / 2)
                    bottom = round(cy + box_height / 2)
                    if writer is not None:
                        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"ball {confidence:.2f}",
                            (left, max(24, top - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )

                message = {
                    "camera_name": args.camera_name,
                    "frame_no": frame_no,
                    "image_size": {"width": width, "height": height},
                    "object": objects,
                    "person": [],
                }
                jsonl.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")))
                jsonl.write("\n")

                if writer is not None:
                    elapsed_in_video = (frame_no - first_frame) / source_fps
                    cv2.putText(
                        frame,
                        f"frame={frame_no} video={frame_no / source_fps:.3f}s sample={elapsed_in_video:.3f}s",
                        (24, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    writer.write(frame)

                processed += 1
                if objects:
                    detected_frames += 1
                detection_count += len(objects)
                confidence_sum += sum(item["status"]["confidence"] for item in objects)
                if processed % max(1, math.floor(source_fps * 10)) == 0:
                    print(
                        f"processed {processed}/{last_frame_exclusive - first_frame} frames",
                        file=sys.stderr,
                    )
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    elapsed = time.monotonic() - started
    summary = {
        "video": str(args.video),
        "model": str(args.model),
        "camera_name": args.camera_name,
        "source": {
            "width": width,
            "height": height,
            "fps": source_fps,
            "total_frames": total_frames,
        },
        "selection": {
            "start_sec": args.start,
            "duration_sec": args.duration,
            "first_frame": first_frame,
            "last_frame_exclusive": first_frame + processed,
        },
        "inference": {
            "conf": args.conf,
            "iou": args.iou,
            "imgsz": args.imgsz,
            "device": args.device,
        },
        "result": {
            "processed_frames": processed,
            "frames_with_detection": detected_frames,
            "detection_count": detection_count,
            "detection_frame_ratio": detected_frames / processed if processed else 0.0,
            "mean_confidence": confidence_sum / detection_count if detection_count else None,
            "wall_time_sec": elapsed,
            "processing_fps": processed / elapsed if elapsed else None,
        },
        "outputs": {"jsonl": str(jsonl_path)},
    }
    if writer is not None:
        summary["outputs"]["overlay"] = str(overlay_path)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
