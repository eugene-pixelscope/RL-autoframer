#!/usr/bin/env python3
"""Export the actor in a recurrent PPO training checkpoint as TorchScript."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl.runtime.policy_model import TemporalAutoframerPolicy


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    actor_state = {key.removeprefix("actor."): value for key, value in state.items()
                   if key.startswith("actor.")}
    if not actor_state:
        raise ValueError("checkpoint does not contain actor.* parameters")
    actor = TemporalAutoframerPolicy().eval()
    actor.load_state_dict(actor_state, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(actor).save(str(args.output))
    print(f"exported update {checkpoint.get('update', 'unknown')} actor to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
