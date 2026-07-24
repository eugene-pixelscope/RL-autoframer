#!/usr/bin/env python3
"""Train a tiny ball-gap GRU augmented with nearby-player context."""

from __future__ import annotations

import argparse
import bisect
import importlib.util
import json
import random
import sqlite3
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BASE_PATH = Path(__file__).with_name("train_ball_gap_gru.py")
SPEC = importlib.util.spec_from_file_location("ball_gap_base", BASE_PATH)
base = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(base)
PLAYERS = 6


def load_person_snapshots(index: Path) -> tuple[list[float], list[dict[int, np.ndarray]]]:
    connection = sqlite3.connect(index)
    metadata = dict(connection.execute("SELECT key,value FROM metadata"))
    rows = connection.execute(
        "SELECT offset,length,t FROM events WHERE rk='person' ORDER BY t"
    ).fetchall()
    connection.close()
    times, snapshots = [], []
    with Path(json.loads(metadata["jsonl"])).open("rb") as source:
        for offset, length, event_t in rows:
            source.seek(offset)
            payload = json.loads(source.read(length)).get("m", {})
            entities = {}
            for person in payload.get("person", []):
                root = person.get("pose", {}).get("root", [])
                if len(root) >= 2:
                    entities[int(person.get("entity_id", -1))] = (
                        np.asarray(root[:2], dtype=np.float32) / 1000
                    )
            times.append(float(event_t)); snapshots.append(entities)
    return times, snapshots


def player_contexts(points: list[dict], times: list[float], snapshots: list[dict]) -> list[np.ndarray]:
    result = []
    for ball in points:
        index = bisect.bisect_right(times, ball["t"]) - 1
        context = np.zeros((PLAYERS, 7), dtype=np.float32)
        if index < 0:
            result.append(context); continue
        current = snapshots[index]
        previous = snapshots[index - 1] if index else {}
        dt = times[index] - times[index - 1] if index else 0
        candidates = []
        for entity_id, position in current.items():
            relative = position - ball["xy"]
            distance = float(np.linalg.norm(relative))
            velocity = np.zeros(2, dtype=np.float32)
            if dt > 1e-3 and entity_id in previous:
                velocity = np.clip((position - previous[entity_id]) / dt, -12, 12)
            unit = relative / max(distance, 1e-3)
            radial = float(np.dot(velocity - ball["v"], unit))
            candidates.append((distance, np.asarray([
                relative[0], relative[1], velocity[0], velocity[1],
                distance, radial, 1,
            ], dtype=np.float32)))
        for row, (_, values) in enumerate(sorted(candidates, key=lambda item: item[0])[:PLAYERS]):
            context[row] = values
        result.append(context)
    return result


def collect(points: list[dict], contexts: list[np.ndarray]):
    pseudo, natural = [], []
    offset = 0
    for track in base.tracks(points):
        # Locate this track in the original chronological point array.
        while points[offset] is not track[0]:
            offset += 1
        times = np.asarray([point["t"] for point in track])
        for anchor in range(base.STEPS - 1, len(track) - 2):
            for wanted in base.HORIZONS:
                target = int(np.searchsorted(times, times[anchor] + wanted))
                if target < len(track):
                    horizon = track[target]["t"] - track[anchor]["t"]
                    if 0.15 <= horizon <= 2:
                        pseudo.append((base.make_features(track, anchor), contexts[offset + anchor],
                                       horizon, track[target]["xy"] - track[anchor]["xy"],
                                       track[target]["t"]))
        offset += len(track)
    for target in range(1, len(points)):
        anchor = target - 1
        horizon = points[target]["t"] - points[anchor]["t"]
        if 0.15 < horizon <= 2 and anchor >= base.STEPS - 1:
            natural.append((base.make_features(points, anchor), contexts[anchor], horizon,
                            points[target]["xy"] - points[anchor]["xy"], points[target]["t"]))
    return pseudo, natural


class PlayerBallGapGRU(nn.Module):
    def __init__(self, feature_mean, feature_scale, player_mean, player_scale,
                 target_mean, target_scale):
        super().__init__()
        self.register_buffer("feature_mean", feature_mean)
        self.register_buffer("feature_scale", feature_scale)
        self.register_buffer("player_mean", player_mean)
        self.register_buffer("player_scale", player_scale)
        self.register_buffer("target_mean", target_mean)
        self.register_buffer("target_scale", target_scale)
        self.gru = nn.GRU(6, 32, batch_first=True)
        self.player_encoder = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(49, 40), nn.SiLU(), nn.Linear(40, 2))

    def forward(self, sequence: torch.Tensor, horizon: torch.Tensor,
                players: torch.Tensor) -> torch.Tensor:
        inertial = sequence[:, -1, 2:4] * horizon
        normalized = (sequence - self.feature_mean) / self.feature_scale
        _, hidden = self.gru(normalized)
        player_normalized = (players - self.player_mean) / self.player_scale
        encoded_players = self.player_encoder(player_normalized)
        valid = players[:, :, 6:7]
        encoded_players = encoded_players.masked_fill(valid <= 0, -1e4)
        pooled = torch.max(encoded_players, dim=1).values
        encoded = torch.cat((hidden[-1], pooled, horizon), dim=1)
        correction = self.head(encoded) * self.target_scale + self.target_mean
        return inertial + correction


def arrays(samples):
    return (np.stack([x[0] for x in samples]).astype(np.float32),
            np.stack([x[1] for x in samples]).astype(np.float32),
            np.asarray([x[2] for x in samples], dtype=np.float32)[:, None],
            np.stack([x[3] for x in samples]).astype(np.float32))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    points = base.load_points(args.index)
    person_times, snapshots = load_person_snapshots(args.index)
    contexts = player_contexts(points, person_times, snapshots)
    pseudo, natural = collect(points, contexts)
    boundary = np.quantile([sample[4] for sample in pseudo], .8)
    train = [sample for sample in pseudo if sample[4] < boundary]
    test = [sample for sample in pseudo if sample[4] >= boundary]
    natural_train = [sample for sample in natural if sample[4] < boundary]
    natural_test = [sample for sample in natural if sample[4] >= boundary]
    train += natural_train * 12
    train_x, train_p, train_h, train_y = arrays(train)
    test_x, test_p, test_h, test_y = arrays(test)
    natural_x, natural_p, natural_h, natural_y = arrays(natural_test)

    ball_valid = train_x[..., 5] > 0
    feature_mean, feature_scale = np.zeros(6, np.float32), np.ones(6, np.float32)
    for column in range(5):
        values = train_x[..., column][ball_valid]
        feature_mean[column], feature_scale[column] = values.mean(), max(values.std(), 1e-3)
    player_valid = train_p[..., 6] > 0
    player_mean, player_scale = np.zeros(7, np.float32), np.ones(7, np.float32)
    for column in range(6):
        values = train_p[..., column][player_valid]
        player_mean[column], player_scale[column] = values.mean(), max(values.std(), 1e-3)
    residual = train_y - train_x[:, -1, 2:4] * train_h
    target_mean, target_scale = residual.mean(0), np.maximum(residual.std(0), 1e-3)
    model = PlayerBallGapGRU(*(torch.from_numpy(value) for value in
        (feature_mean, feature_scale, player_mean, player_scale, target_mean, target_scale)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loader = DataLoader(TensorDataset(*(torch.from_numpy(value) for value in
        (train_x, train_h, train_p, train_y))), batch_size=args.batch_size,
        shuffle=True, pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    for epoch in range(args.epochs):
        model.train(); total = 0.0
        for sequence, horizon, players, target in loader:
            sequence, horizon, players, target = (value.to(device) for value in
                                                   (sequence, horizon, players, target))
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(sequence, horizon, players), target, beta=1)
            loss.backward(); optimizer.step(); total += float(loss.detach()) * len(sequence)
        print(f"epoch {epoch + 1:02d}/{args.epochs} loss={total / len(train_x):.6f}")
    model.cpu().eval(); args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(model).save(str(args.output))
    with torch.inference_mode():
        predicted = model(torch.from_numpy(test_x), torch.from_numpy(test_h), torch.from_numpy(test_p))
        natural_predicted = model(torch.from_numpy(natural_x), torch.from_numpy(natural_h),
                                  torch.from_numpy(natural_p))
        natural_constant = torch.from_numpy(natural_x[:, -1, 2:4] * natural_h)
    report = {
        "model": "ball_player_gap_gru_v1", "nearby_players": PLAYERS,
        "train_samples": len(train_x), "test_samples": len(test_x),
        "natural_gap_train_count": len(natural_train),
        "natural_gap_test_count": len(natural_test), "device": str(device),
        "masked_gap_metrics": base.metrics(predicted, torch.from_numpy(test_y)),
        "natural_gap_metrics": {
            "player_gru": base.metrics(natural_predicted, torch.from_numpy(natural_y)),
            "last_position": base.metrics(torch.zeros_like(natural_predicted), torch.from_numpy(natural_y)),
            "constant_velocity": base.metrics(natural_constant, torch.from_numpy(natural_y)),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
