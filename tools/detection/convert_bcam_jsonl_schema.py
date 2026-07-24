#!/usr/bin/env python3
"""Convert legacy b-cam detections JSONL to the exact MQ payload schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert(message: dict) -> dict:
    if isinstance(message.get("object"), list) and isinstance(message.get("person"), list):
        return message
    objects = []
    persons = []
    for detection in message.get("detections", []):
        item = {
            "role": "unidentified" if detection.get("class_name") == "person" else detection.get("class_name", "unknown"),
            "bbox": {"xywh_px": detection.get("xywh_px")},
            "status": {"confidence": detection.get("confidence")},
        }
        (persons if detection.get("class_name") == "person" else objects).append(item)
    return {
        "camera_name": message.get("camera_name"),
        "frame_no": message.get("frame_no"),
        "image_size": message.get("image_size"),
        "object": objects,
        "person": persons,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    count = 0
    with args.source.open("r", encoding="utf-8") as source, args.destination.open("x", encoding="utf-8") as destination:
        for line in source:
            destination.write(json.dumps(convert(json.loads(line)), ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    print(f"converted {count:,} messages: {args.destination}")


if __name__ == "__main__":
    main()
