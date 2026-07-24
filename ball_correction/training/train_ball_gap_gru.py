#!/usr/bin/env python3
"""Train a tiny CPU-oriented GRU to fill artificial gaps in t-cam ball tracks."""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


STEPS = 12
HORIZONS = (0.2, 0.35, 0.5, 0.75, 1.0, 1.5)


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
                (item for item in event.get("m", {}).get("object", [])
                 if item.get("role") == "ball" and len(item.get("pose", {}).get("root", [])) >= 2),
                None,
            )
            if ball is None:
                continue
            root = ball["pose"]["root"]
            velocity = ball.get("status", {}).get("velocity_mps", [0, 0, 0])
            confidence = ball.get("status", {}).get("confidence", 1.0)
            points.append({
                "t": float(event_t),
                "xy": np.asarray(root[:2], dtype=np.float32) / 1000,
                "v": np.asarray(velocity[:2], dtype=np.float32),
                "confidence": float(confidence if confidence is not None else 0.0),
            })
    return points


def tracks(points: list[dict], maximum_gap: float = 0.15) -> list[list[dict]]:
    result, current = [], []
    for point in points:
        if current and point["t"] - current[-1]["t"] > maximum_gap:
            if len(current) >= STEPS + 4:
                result.append(current)
            current = []
        current.append(point)
    if len(current) >= STEPS + 4:
        result.append(current)
    return result


def make_features(track: list[dict], anchor: int) -> np.ndarray:
    sequence = track[max(0, anchor - STEPS + 1):anchor + 1]
    features = np.zeros((STEPS, 6), dtype=np.float32)
    start = STEPS - len(sequence)
    origin = track[anchor]
    for row, point in enumerate(sequence, start):
        features[row, :2] = point["xy"] - origin["xy"]
        features[row, 2:4] = point["v"]
        features[row, 4] = point["t"] - origin["t"]
        features[row, 5] = 1
    return features


def build_samples(points: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    samples = []
    for track in tracks(points):
        times = np.asarray([point["t"] for point in track])
        for anchor in range(STEPS - 1, len(track) - 2):
            for wanted in HORIZONS:
                target = int(np.searchsorted(times, times[anchor] + wanted))
                if target >= len(track):
                    continue
                horizon = track[target]["t"] - track[anchor]["t"]
                if 0.15 <= horizon <= 2.0:
                    samples.append((
                        make_features(track, anchor),
                        np.float32(horizon),
                        (track[target]["xy"] - track[anchor]["xy"]).astype(np.float32),
                        track[target]["t"],
                    ))
    x = np.stack([sample[0] for sample in samples])
    horizon = np.asarray([sample[1] for sample in samples], dtype=np.float32)[:, None]
    y = np.stack([sample[2] for sample in samples])
    timestamp = np.asarray([sample[3] for sample in samples])
    boundary = np.quantile(timestamp, 0.8)
    train = timestamp < boundary
    return x[train], horizon[train], y[train]


class BallGapGRU(nn.Module):
    def __init__(self, feature_mean, feature_scale, target_mean, target_scale):
        super().__init__()
        self.register_buffer("feature_mean", feature_mean)
        self.register_buffer("feature_scale", feature_scale)
        self.register_buffer("target_mean", target_mean)
        self.register_buffer("target_scale", target_scale)
        self.gru = nn.GRU(6, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(33, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, sequence: torch.Tensor, horizon: torch.Tensor) -> torch.Tensor:
        inertial = sequence[:, -1, 2:4] * horizon
        normalized = (sequence - self.feature_mean) / self.feature_scale
        _, hidden = self.gru(normalized)
        encoded = torch.cat((hidden[-1], horizon), dim=1)
        correction = self.head(encoded) * self.target_scale + self.target_mean
        return inertial + correction


def metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict:
    error = torch.linalg.vector_norm(prediction - target, dim=1).cpu().numpy()
    return {
        "count": int(error.size),
        "median_m": round(float(np.median(error)), 4),
        "mean_m": round(float(np.mean(error)), 4),
        "p80_m": round(float(np.quantile(error, 0.8)), 4),
        "p95_m": round(float(np.quantile(error, 0.95)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    points = load_points(args.index)
    all_x, all_h, all_y = build_samples(points)
    # Rebuild the deterministic temporal split indices without retaining a second
    # full copy of the training set in the serialized model.
    full = []
    for track in tracks(points):
        times = np.asarray([point["t"] for point in track])
        for anchor in range(STEPS - 1, len(track) - 2):
            for wanted in HORIZONS:
                target = int(np.searchsorted(times, times[anchor] + wanted))
                if target < len(track):
                    horizon = track[target]["t"] - track[anchor]["t"]
                    if 0.15 <= horizon <= 2.0:
                        full.append((make_features(track, anchor), horizon,
                                     track[target]["xy"] - track[anchor]["xy"], track[target]["t"]))
    boundary = np.quantile([item[3] for item in full], 0.8)
    test = [item for item in full if item[3] >= boundary]
    test_x = np.stack([item[0] for item in test]).astype(np.float32)
    test_h = np.asarray([item[1] for item in test], dtype=np.float32)[:, None]
    test_y = np.stack([item[2] for item in test]).astype(np.float32)

    # Natural receive gaps are rare compared with artificial masks but are the
    # deployment distribution that matters.  Use only chronologically earlier
    # gaps for training and keep later gaps as a leakage-free validation set.
    natural = []
    for target in range(1, len(points)):
        anchor = target - 1
        horizon = points[target]["t"] - points[anchor]["t"]
        if 0.15 < horizon <= 2.0 and anchor >= STEPS - 1:
            natural.append((
                make_features(points, anchor), horizon,
                points[target]["xy"] - points[anchor]["xy"], points[target]["t"],
            ))
    natural_train = [item for item in natural if item[3] < boundary]
    natural_test = [item for item in natural if item[3] >= boundary]
    # A moderate repeat factor gives real gaps influence without overwhelming
    # the much broader artificial-mask trajectory set.
    repeat = 12
    if natural_train:
        all_x = np.concatenate((all_x, np.repeat(
            np.stack([item[0] for item in natural_train]).astype(np.float32), repeat, axis=0)))
        all_h = np.concatenate((all_h, np.repeat(
            np.asarray([item[1] for item in natural_train], dtype=np.float32)[:, None], repeat, axis=0)))
        all_y = np.concatenate((all_y, np.repeat(
            np.stack([item[2] for item in natural_train]).astype(np.float32), repeat, axis=0)))

    valid = all_x[..., 5] > 0
    feature_mean = np.zeros(6, dtype=np.float32)
    feature_scale = np.ones(6, dtype=np.float32)
    for column in range(5):
        values = all_x[..., column][valid]
        feature_mean[column], feature_scale[column] = values.mean(), max(values.std(), 1e-3)
    residual = all_y - all_x[:, -1, 2:4] * all_h
    target_mean, target_scale = residual.mean(0), np.maximum(residual.std(0), 1e-3)
    model = BallGapGRU(*(torch.from_numpy(value) for value in
                         (feature_mean, feature_scale, target_mean, target_scale)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(all_x), torch.from_numpy(all_h),
                                      torch.from_numpy(all_y)), batch_size=args.batch_size,
                        shuffle=True, pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    for epoch in range(args.epochs):
        model.train(); total = 0.0
        for sequence, horizon, target in loader:
            sequence, horizon, target = sequence.to(device), horizon.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(sequence, horizon), target, beta=1.0)
            loss.backward(); optimizer.step(); total += float(loss.detach()) * len(sequence)
        print(f"epoch {epoch + 1:02d}/{args.epochs} loss={total / len(all_x):.6f}")

    model.cpu().eval()
    scripted = torch.jit.script(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(args.output))
    with torch.inference_mode():
        prediction = model(torch.from_numpy(test_x), torch.from_numpy(test_h))
        last_position = torch.zeros_like(prediction)
        velocity = torch.from_numpy(test_x[:, -1, 2:4])
        constant_velocity = velocity * torch.from_numpy(test_h)
        natural_x = torch.from_numpy(np.stack([item[0] for item in natural_test]).astype(np.float32))
        natural_h = torch.from_numpy(np.asarray(
            [item[1] for item in natural_test], dtype=np.float32)[:, None])
        natural_y = torch.from_numpy(np.stack(
            [item[2] for item in natural_test]).astype(np.float32))
        natural_prediction = model(natural_x, natural_h)
        natural_constant_velocity = natural_x[:, -1, 2:4] * natural_h
    report = {
        "model": "ball_gap_gru_v1", "steps": STEPS, "hidden_size": 32,
        "train_samples": int(len(all_x)), "test_samples": int(len(test_x)),
        "natural_gap_train_count": len(natural_train),
        "natural_gap_test_count": len(natural_test),
        "device": str(device), "metrics": {
            "gru": metrics(prediction, torch.from_numpy(test_y)),
            "last_position": metrics(last_position, torch.from_numpy(test_y)),
            "constant_velocity": metrics(constant_velocity, torch.from_numpy(test_y)),
        },
        "natural_gap_metrics": {
            "gru": metrics(natural_prediction, natural_y),
            "last_position": metrics(torch.zeros_like(natural_y), natural_y),
            "constant_velocity": metrics(natural_constant_velocity, natural_y),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
