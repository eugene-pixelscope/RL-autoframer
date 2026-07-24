#!/usr/bin/env python3
"""Evaluate an exported camera-conditioned TorchScript policy deterministically."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl.training import framing_environment as environment
from rl.training.train_autoframer_recurrent_ppo import fixed_evaluation


class ActorOnly:
    def __init__(self, actor: torch.jit.ScriptModule):
        self.actor = actor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--field-config", type=Path, required=True)
    parser.add_argument("--bcam", type=Path, required=True)
    parser.add_argument("--sync", type=Path, required=True)
    parser.add_argument("--physics-ball-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--scenarios", type=int, default=6)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    replay = environment.build_replay(
        args.index, args.field_config, args.bcam, args.sync,
        args.physics_ball_model)
    evaluation_replay = {**replay}
    _, cameras = environment.simulator.load_scene_config(args.field_config)
    if "Test-Center-High" in cameras:
        camera = cameras["Test-Center-High"]
        evaluation_replay["camera_names"] = [*replay["camera_names"], "Test-Center-High"]
        extra = torch.tensor([[
            camera["world_position"][axis] / 1000 for axis in ("x", "y", "z")
        ]], dtype=torch.float32).numpy()
        evaluation_replay["camera_xyz"] = np.concatenate(
            (replay["camera_xyz"], extra))
    actor = torch.jit.load(str(args.model), map_location=device).eval()
    metrics = fixed_evaluation(
        ActorOnly(actor), environment, evaluation_replay, device,
        args.steps, args.scenarios, 10.0)
    report = {
        "model": str(args.model),
        "policy_contract": "camera_conditioned_autoframer.v2",
        "device": str(device),
        "steps": args.steps,
        "scenarios_per_camera": args.scenarios,
        **metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
