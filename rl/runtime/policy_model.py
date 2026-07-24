"""Deployable temporal autoframer policy architecture.

The actor consumes deployable observations only.  A training-only critic may
use privileged simulator truth, but is intentionally absent from the scripted
runtime artifact.

TorchScript forward contract::

    action, next_hidden = model(
        ball,        # float32 [B, 16]
        persons,     # float32 [B, 24, 10]
        person_mask, # float32 [B, 24], 1=valid
        bcam,        # float32 [B, 8]
        camera,      # float32 [B, 20]
        dynamics,    # float32 [B, 14]
        hidden,      # float32 [B, 64]
    )

``action`` is ``tanh`` bounded and represents ``dx``, ``dy`` and
``delta_log_coverage``.  Unit conversion and the px-auto-framer JSON contract
belong to :class:`rl.runtime.policy_runtime.FramingPolicyRuntime`.
"""

from __future__ import annotations

import torch
from torch import nn


BALL_FEATURES = 16
PERSON_FEATURES = 10
MAX_PERSONS = 24
BCAM_FEATURES = 8
CAMERA_FEATURES = 20
DYNAMICS_FEATURES = 14
HIDDEN_SIZE = 64


class PlayerSetEncoder(nn.Module):
    """Permutation-invariant attention pooling over a variable player set."""

    def __init__(self) -> None:
        super().__init__()
        self.item = nn.Sequential(
            nn.Linear(PERSON_FEATURES, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(),
        )
        self.attention = nn.Linear(32, 1)

    def forward(self, persons: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        encoded = self.item(persons)
        logits = self.attention(encoded).squeeze(-1)
        valid = mask > 0
        logits = logits.masked_fill(~valid, -1e4)
        weight = torch.softmax(logits, dim=1) * mask
        weight = weight / torch.clamp(weight.sum(1, keepdim=True), min=1e-6)
        pooled = (encoded * weight.unsqueeze(-1)).sum(1)
        any_valid = (mask.sum(1, keepdim=True) > 0).to(pooled.dtype)
        return pooled * any_valid


class TemporalAutoframerPolicy(nn.Module):
    """Small GRU actor suitable for CPU inference above 30 Hz."""

    def __init__(self) -> None:
        super().__init__()
        self.ball_encoder = nn.Sequential(
            nn.Linear(BALL_FEATURES, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.player_encoder = PlayerSetEncoder()
        self.bcam_encoder = nn.Sequential(
            nn.Linear(BCAM_FEATURES, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU())
        self.camera_encoder = nn.Sequential(
            nn.Linear(CAMERA_FEATURES, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.dynamics_encoder = nn.Sequential(
            nn.Linear(DYNAMICS_FEATURES, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU())
        self.fusion = nn.Sequential(nn.Linear(128, 96), nn.SiLU())
        self.memory = nn.GRUCell(96, HIDDEN_SIZE)
        self.actor = nn.Sequential(nn.Linear(HIDDEN_SIZE, 32), nn.SiLU(), nn.Linear(32, 3))

    @torch.jit.export
    def forward_latent(self, ball: torch.Tensor, persons: torch.Tensor,
                       person_mask: torch.Tensor, bcam: torch.Tensor,
                       camera: torch.Tensor, dynamics: torch.Tensor,
                       hidden: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        fused = self.fusion(torch.cat((
            self.ball_encoder(ball), self.player_encoder(persons, person_mask),
            self.bcam_encoder(bcam), self.camera_encoder(camera),
            self.dynamics_encoder(dynamics)), dim=1))
        next_hidden = self.memory(fused, hidden)
        return self.actor(next_hidden), next_hidden

    def forward(self, ball: torch.Tensor, persons: torch.Tensor,
                person_mask: torch.Tensor, bcam: torch.Tensor,
                camera: torch.Tensor, dynamics: torch.Tensor,
                hidden: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        latent, next_hidden = self.forward_latent(
            ball, persons, person_mask, bcam, camera, dynamics, hidden)
        return torch.tanh(latent), next_hidden


class AsymmetricValueNetwork(nn.Module):
    """Training-only critic using actor memory plus simulator-only features."""

    def __init__(self, privileged_features: int) -> None:
        super().__init__()
        self.value = nn.Sequential(
            nn.Linear(HIDDEN_SIZE + privileged_features, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, hidden: torch.Tensor, privileged: torch.Tensor) -> torch.Tensor:
        return self.value(torch.cat((hidden, privileged), dim=1)).squeeze(-1)
