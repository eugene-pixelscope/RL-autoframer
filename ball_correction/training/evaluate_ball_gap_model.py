#!/usr/bin/env python3
"""Evaluate ball gap-fill models against the first observation after each gap."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
from pathlib import Path


def load_points(index: Path) -> list[dict]:
    connection = sqlite3.connect(index)
    metadata = dict(connection.execute("SELECT key,value FROM metadata"))
    rows = connection.execute(
        "SELECT offset,length,t FROM events WHERE rk='ball' ORDER BY t"
    ).fetchall()
    connection.close()
    points = []
    with Path(json.loads(metadata["jsonl"])).open("rb") as source:
        for offset, length, event_t in rows:
            source.seek(offset)
            event = json.loads(source.read(length))
            ball = next(
                (
                    item
                    for item in event.get("m", {}).get("object", [])
                    if item.get("role") == "ball"
                    and len(item.get("pose", {}).get("root", [])) >= 3
                ),
                None,
            )
            if ball is None:
                continue
            points.append(
                {
                    "t": float(event_t),
                    "root": [float(value) / 1000 for value in ball["pose"]["root"][:3]],
                    "velocity": [
                        float(value)
                        for value in ball.get("status", {}).get("velocity_mps", [0, 0, 0])[:3]
                    ],
                }
            )
    return points


def predict(point: dict, duration: float, damping: float) -> list[float]:
    root, velocity = point["root"], point["velocity"]
    travel = duration if damping <= 0 else (1 - math.exp(-damping * duration)) / damping
    return [root[0] + velocity[0] * travel, root[1] + velocity[1] * travel]


def percentile(values: list[float], ratio: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * ratio))]


def summarize(errors: list[float]) -> dict:
    return {
        "count": len(errors),
        "median_m": round(statistics.median(errors), 4),
        "mean_m": round(statistics.mean(errors), 4),
        "p80_m": round(percentile(errors, 0.8), 4),
        "p95_m": round(percentile(errors, 0.95), 4),
    }


def evaluate(points: list[dict], minimum_gap: float, maximum_gap: float, damping: float) -> dict:
    bins = [(0.15, 0.5), (0.5, 1.0), (1.0, 2.0), (minimum_gap, maximum_gap)]
    cases = []
    for previous, observed in zip(points, points[1:]):
        duration = observed["t"] - previous["t"]
        if not minimum_gap < duration <= maximum_gap:
            continue
        # This reconstruction was calibrated under a z=0 hypothesis. Ignore its
        # z output and evaluate only the observable field-plane position.
        actual = observed["root"][:2]
        predictions = {
            "last_position": previous["root"][:2],
            "constant_velocity": predict(previous, duration, 0.0),
            "damped_ground_motion": predict(previous, duration, damping),
        }
        cases.append(
            {
                "gap_sec": duration,
                "errors": {
                    name: math.dist(position, actual) for name, position in predictions.items()
                },
            }
        )
    results = []
    for low, high in bins:
        selected = [case for case in cases if low < case["gap_sec"] <= high]
        if not selected:
            continue
        results.append(
            {
                "range_sec": [low, high],
                "models": {
                    name: summarize([case["errors"][name] for case in selected])
                    for name in selected[0]["errors"]
                },
            }
        )
    return {
        "method": "natural_gap_first_reappearance_field_plane_error",
        "coordinate_assumption": "z=0; evaluate x/y only",
        "minimum_gap_sec": minimum_gap,
        "maximum_gap_sec": maximum_gap,
        "damping_per_sec": damping,
        "case_count": len(cases),
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--min-gap", type=float, default=0.15)
    parser.add_argument("--max-gap", type=float, default=2.0)
    parser.add_argument("--damping", type=float, default=2.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(load_points(args.index), args.min_gap, args.max_gap, args.damping)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
