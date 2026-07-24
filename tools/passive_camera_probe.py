#!/usr/bin/env python3
"""Passively sample camera-server target/actual PTZF without moving a camera."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import urllib.request


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def summarize(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": statistics.fmean(values) if values else None,
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:21111")
    parser.add_argument("--camera", default="Goalpost-R")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--poll-hz", type=float, default=50.0)
    args = parser.parse_args()

    url = f"{args.base_url.rstrip('/')}/api/state-all"
    deadline = time.monotonic() + args.seconds
    period = 1.0 / args.poll_hz
    samples: list[dict[str, float]] = []
    source_updates: list[float] = []
    last_source_time: str | None = None
    last_source_monotonic: float | None = None

    while time.monotonic() < deadline:
        started = time.monotonic()
        with urllib.request.urlopen(url, timeout=2.0) as response:
            state = json.load(response)
        camera = state["camera_manager_state_all"]["name_to_camera_state_all"][args.camera]
        target = camera["camera_common_state_all"]["state"]["ptzf_target"]
        # Controller dynamics use ptzf_now. unbiased_ptzf_now is the
        # calibration-corrected projection value consumed by px-overlay.
        actual = camera["state"]["ptzf_now"]
        source_time = actual.get("update_time")
        now = time.monotonic()
        if source_time and source_time != last_source_time:
            if last_source_monotonic is not None:
                source_updates.append(now - last_source_monotonic)
            last_source_time = source_time
            last_source_monotonic = now
        samples.append({
            "pan_error": abs(float(target["pan"]) - float(actual["pan"])),
            "tilt_error": abs(float(target["tilt"]) - float(actual["tilt"])),
            "hfov_error": abs(float(target["hfov_angle"]) - float(actual["hfov_angle"])),
            "request_ms": (now - started) * 1000.0,
        })
        time.sleep(max(0.0, period - (time.monotonic() - started)))

    update_hz = [1.0 / value for value in source_updates if value > 0.0]
    result = {
        "camera": args.camera,
        "duration_s": args.seconds,
        "http_samples": len(samples),
        "distinct_feedback_samples": len(source_updates) + (1 if last_source_time else 0),
        "feedback_hz": summarize(update_hz),
        "request_ms": summarize([sample["request_ms"] for sample in samples]),
        "absolute_error_deg": {
            "pan": summarize([sample["pan_error"] for sample in samples]),
            "tilt": summarize([sample["tilt_error"] for sample in samples]),
            "hfov_half_angle": summarize([sample["hfov_error"] for sample in samples]),
        },
    }
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
