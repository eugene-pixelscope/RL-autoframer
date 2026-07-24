"""Python facade over the C++ t-cam ball interpolator.

This module does not reimplement inference in Python.  It parses the existing
MQ JSON, calls the native ``_ball_interpolator`` binding, and converts the C++
result to :class:`~rl.runtime.contracts.BallBelief`.

Typical preprocessing integration::

    import time
    from ball_correction import BallInterpolator

    interpolator = BallInterpolator("models/physics_player_ball_v1.pt")

    # MQ receive callbacks. Use arrival time from one monotonic clock.
    interpolator.ingest_person_message(person_body, time.monotonic())
    interpolator.ingest_ball_message(ball_body, time.monotonic())

    # px-auto-framer's 30 Hz tick, before EntityCache/TargetResolver.
    belief = interpolator.predict(time.monotonic())
    if belief is not None:
        corrected_body = belief.to_autoframer_ball_message(time.time())

For native C++ usage include ``px/ball_interpolator.hpp``.  The C++ API is the
authoritative implementation; this facade is only JSON and dataclass glue.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from rl.runtime.contracts import BallBelief


class BallInterpolator:
    """Parse autoframer MQ bodies and invoke the shared C++ interpolator.

    Args:
        model_path: TorchScript ``physics_player_ball_v1.pt`` path.
        maximum_horizon_s: Stop returning a belief after this ball-data gap.
        fresh_observation_s: Keep very recent real observations anchored instead
            of applying a learned positional residual.

    The class is stateful. Create one instance per independent t-cam stream and
    call :meth:`reset` when replay seeks backwards or the match changes.
    """

    def __init__(self, model_path: str | Path, maximum_horizon_s: float = 2.0,
                 fresh_observation_s: float = .05):
        try:
            # Importing torch first loads the LibTorch shared libraries used by
            # extensions built from the uv wheel.
            import torch  # noqa: F401
            from . import _ball_interpolator as native
        except ImportError as error:
            raise RuntimeError(
                "C++ binding is not built. Run the CMake/uv commands in "
                "docs/autoframer_ml_integration.md"
            ) from error
        self._native_module = native
        self._native = native.BallInterpolator(
            str(model_path), maximum_horizon_s, fresh_observation_s)

    def ingest_ball_message(self, message: Mapping[str, Any], received_at_s: float) -> bool:
        """Ingest the highest-confidence ``role=ball`` object from an MQ body.

        Returns ``False`` when no valid ball exists. ``received_at_s`` must be a
        process monotonic time, not a payload epoch/source timestamp.
        """

        candidates = [item for item in message.get("object", [])
                      if item.get("role") == "ball"
                      and len(item.get("pose", {}).get("root", [])) >= 2]
        if not candidates:
            return False
        def confidence(item: Mapping[str, Any]) -> float:
            value = item.get("status", {}).get("confidence")
            return 1.0 if value is None else float(value)
        ball = max(candidates, key=confidence)
        root = list(ball["pose"]["root"])
        root += [0] * (3 - len(root))
        velocity = list(ball.get("status", {}).get("velocity_mps", [0, 0, 0]))
        velocity += [0] * (3 - len(velocity))
        observation = self._native_module.BallObservation()
        observation.received_at_s = float(received_at_s)
        observation.position_m = [float(value) / 1000 for value in root[:3]]
        observation.velocity_mps = [float(value) for value in velocity[:3]]
        observation.confidence = confidence(ball)
        observation.entity_id = str(ball.get("entity_id", "ball"))
        self._native.ingest_ball(observation)
        return True

    def ingest_person_message(self, message: Mapping[str, Any], received_at_s: float) -> int:
        """Replace the latest person snapshot from the existing person MQ body.

        C++ estimates per-ID velocity from consecutive snapshots. The return
        value is the number of valid persons passed to the native core.
        """

        persons = []
        for item in message.get("person", []):
            root = item.get("pose", {}).get("root", [])
            if len(root) < 2:
                continue
            root = list(root) + [0] * (3 - len(root))
            person = self._native_module.PersonObservation()
            person.entity_id = str(item.get("entity_id", ""))
            if not person.entity_id:
                continue
            person.position_m = [float(value) / 1000 for value in root[:3]]
            person.confidence = float(item.get("status", {}).get("confidence") or 1)
            persons.append(person)
        self._native.ingest_person_snapshot(float(received_at_s), persons)
        return len(persons)

    def predict(self, now_s: float) -> BallBelief | None:
        """Return the corrected current ball belief, or ``None`` when stale."""

        value = self._native.predict(float(now_s))
        if value is None:
            return None
        covariance = np.asarray(value.covariance_m2, np.float32).reshape(2, 2)
        mode_names = ("stationary", "ground", "inertial", "interaction")
        return BallBelief(
            evaluated_at_s=value.evaluated_at_s,
            source_received_at_s=value.source_received_at_s,
            position_m=np.asarray(value.position_m, np.float32),
            velocity_mps=np.asarray(value.velocity_mps, np.float32),
            covariance_m2=covariance,
            confidence=value.confidence,
            observed=value.observed,
            age_s=value.age_s,
            modes=dict(zip(mode_names, value.mode_probabilities)),
            entity_id=value.entity_id,
        )

    def reset(self) -> None:
        """Clear all ball/person history, for replay seek or stream restart."""

        self._native.reset()
