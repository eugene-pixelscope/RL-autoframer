#!/usr/bin/env python3
"""Train one physics-informed player/ball gap predictor for CPU inference."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


ball_base = load_module("ball_gap_base", "train_ball_gap_gru.py")
player_base = load_module("player_gap_base", "train_ball_player_gru.py")


class PhysicsPlayerBallModel(nn.Module):
    """Learn mode weights and a bounded residual over explicit physics candidates."""

    def __init__(self, feature_mean, feature_scale, player_mean, player_scale):
        super().__init__()
        self.register_buffer("feature_mean", feature_mean)
        self.register_buffer("feature_scale", feature_scale)
        self.register_buffer("player_mean", player_mean)
        self.register_buffer("player_scale", player_scale)
        self.gru = nn.GRU(6, 32, batch_first=True)
        self.player_encoder = nn.Sequential(
            nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU()
        )
        # 4 mode logits, 2 bounded residuals, log sigma x/y and correlation.
        self.head = nn.Sequential(nn.Linear(49, 48), nn.SiLU(), nn.Linear(48, 9))

    def forward(self, sequence: torch.Tensor, horizon: torch.Tensor,
                players: torch.Tensor) -> torch.Tensor:
        normalized = (sequence - self.feature_mean) / self.feature_scale
        _, hidden = self.gru(normalized)
        player_normalized = (players - self.player_mean) / self.player_scale
        encoded_players = self.player_encoder(player_normalized)
        valid = players[:, :, 6:7]
        encoded_players = encoded_players.masked_fill(valid <= 0, -1e4)
        pooled = torch.max(encoded_players, dim=1).values
        raw = self.head(torch.cat((hidden[-1], pooled, horizon), dim=1))
        weights = torch.softmax(raw[:, :4], dim=1)

        velocity = sequence[:, -1, 2:4]
        stationary = torch.zeros_like(velocity)
        damping = 2.0
        travel = (1 - torch.exp(-damping * horizon)) / damping
        ground = velocity * travel
        inertial = velocity * horizon
        # Nearest-player position at the requested horizon, relative to the ball.
        interaction = players[:, 0, :2] + players[:, 0, 2:4] * horizon
        interaction = interaction * players[:, 0, 6:7]
        candidates = torch.stack((stationary, ground, inertial, interaction), dim=1)
        physics = torch.sum(candidates * weights.unsqueeze(-1), dim=1)

        residual_bound = 1.5 + 2.5 * horizon
        residual = torch.tanh(raw[:, 4:6]) * residual_bound
        position = physics + residual
        sigma = nn.functional.softplus(raw[:, 6:8]) + 0.25
        rho = torch.tanh(raw[:, 8:9]) * 0.95
        return torch.cat((position, sigma, rho, weights), dim=1)


def arrays(samples):
    return player_base.arrays(samples)


def distribution_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mean, sx, sy, rho = output[:, :2], output[:, 2], output[:, 3], output[:, 4]
    dx, dy = target[:, 0] - mean[:, 0], target[:, 1] - mean[:, 1]
    one_minus = torch.clamp(1 - rho * rho, min=1e-3)
    quadratic = ((dx / sx) ** 2 + (dy / sy) ** 2 - 2 * rho * dx * dy / (sx * sy))
    nll = torch.log(sx * sy * torch.sqrt(one_minus)) + 0.5 * quadratic / one_minus
    return nll.mean() + 0.15 * nn.functional.smooth_l1_loss(mean, target, beta=1)


def evaluate(model, x, p, h, y):
    with torch.inference_mode():
        output = model(torch.from_numpy(x), torch.from_numpy(h), torch.from_numpy(p))
    error = ball_base.metrics(output[:, :2], torch.from_numpy(y))
    modes = output[:, 5:9].mean(0).tolist()
    sigma = torch.sqrt(output[:, 2] * output[:, 3]).numpy()
    return error, {
        "stationary": round(modes[0], 4), "ground": round(modes[1], 4),
        "inertial": round(modes[2], 4), "interaction": round(modes[3], 4),
    }, {"median_m": round(float(np.median(sigma)), 4),
        "p95_m": round(float(np.quantile(sigma, .95)), 4)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    points = ball_base.load_points(args.index)
    person_times, snapshots = player_base.load_person_snapshots(args.index)
    contexts = player_base.player_contexts(points, person_times, snapshots)
    pseudo, natural = player_base.collect(points, contexts)
    boundary = np.quantile([sample[4] for sample in pseudo], .8)
    train = [sample for sample in pseudo if sample[4] < boundary]
    test = [sample for sample in pseudo if sample[4] >= boundary]
    natural_train = [sample for sample in natural if sample[4] < boundary]
    natural_test = [sample for sample in natural if sample[4] >= boundary]
    train += natural_train * 12
    train_x, train_p, train_h, train_y = arrays(train)
    test_x, test_p, test_h, test_y = arrays(test)
    natural_x, natural_p, natural_h, natural_y = arrays(natural_test)

    valid = train_x[..., 5] > 0
    feature_mean, feature_scale = np.zeros(6, np.float32), np.ones(6, np.float32)
    for column in range(5):
        values = train_x[..., column][valid]
        feature_mean[column], feature_scale[column] = values.mean(), max(values.std(), 1e-3)
    player_valid = train_p[..., 6] > 0
    player_mean, player_scale = np.zeros(7, np.float32), np.ones(7, np.float32)
    for column in range(6):
        values = train_p[..., column][player_valid]
        player_mean[column], player_scale[column] = values.mean(), max(values.std(), 1e-3)

    model = PhysicsPlayerBallModel(*(torch.from_numpy(value) for value in
        (feature_mean, feature_scale, player_mean, player_scale)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loader = DataLoader(TensorDataset(*(torch.from_numpy(value) for value in
        (train_x, train_h, train_p, train_y))), batch_size=args.batch_size,
        shuffle=True, pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-4)
    for epoch in range(args.epochs):
        model.train(); total = 0.0
        for sequence, horizon, players, target in loader:
            sequence, horizon, players, target = (value.to(device) for value in
                                                   (sequence, horizon, players, target))
            optimizer.zero_grad(set_to_none=True)
            output = model(sequence, horizon, players)
            loss = distribution_loss(output, target)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step(); total += float(loss.detach()) * len(sequence)
        print(f"epoch {epoch + 1:02d}/{args.epochs} loss={total / len(train_x):.6f}")

    model.cpu().eval(); args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(model).save(str(args.output))
    masked_metrics, masked_modes, masked_sigma = evaluate(
        model, test_x, test_p, test_h, test_y)
    natural_metrics, natural_modes, natural_sigma = evaluate(
        model, natural_x, natural_p, natural_h, natural_y)
    constant = torch.from_numpy(natural_x[:, -1, 2:4] * natural_h)
    report = {
        "model": "physics_player_ball_v1", "train_samples": len(train_x),
        "test_samples": len(test_x), "natural_gap_test_count": len(natural_test),
        "device": str(device),
        "masked_gap": {"metrics": masked_metrics, "mean_modes": masked_modes,
                       "uncertainty": masked_sigma},
        "natural_gap": {"metrics": natural_metrics, "mean_modes": natural_modes,
                        "uncertainty": natural_sigma,
                        "constant_velocity": ball_base.metrics(
                            constant, torch.from_numpy(natural_y))},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
