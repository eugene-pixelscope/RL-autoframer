"""Typed deployment contracts matching ``px-auto-framer`` and camera-server.

World-space MQ coordinates use millimetres.  Internal model geometry uses
metres.  ``FramingCommand.coverage_m`` is the horizontal coverage diameter on
the target plane; it is serialized into the legacy ``hfov`` JSON field because
that is the current camera-server contract.  It is *not* an angle in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


def _vec(values: Sequence[float], size: int, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {result.shape}")
    return result


@dataclass(frozen=True)
class BallObservation:
    """One t-cam ball measurement converted to metres.

    ``received_at_s`` must come from the receiver's monotonic clock.  Do not
    derive interpolation age from payload ``timestamp``/``source_timestamp_us``
    because the recorded sources use different clock domains.
    """

    received_at_s: float
    position_m: np.ndarray
    velocity_mps: np.ndarray
    confidence: float
    entity_id: str = "ball"

    def __post_init__(self) -> None:
        object.__setattr__(self, "position_m", _vec(self.position_m, 3, "position_m"))
        object.__setattr__(self, "velocity_mps", _vec(self.velocity_mps, 3, "velocity_mps"))


@dataclass(frozen=True)
class PersonObservation:
    """Latest t-cam person state in metres and metres/second."""

    entity_id: str
    received_at_s: float
    position_m: np.ndarray
    velocity_mps: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    confidence: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "position_m", _vec(self.position_m, 3, "position_m"))
        object.__setattr__(self, "velocity_mps", _vec(self.velocity_mps, 3, "velocity_mps"))


@dataclass(frozen=True)
class BallBelief:
    """Observed or interpolated ball state consumed by the learned autoframer.

    ``confidence`` is a model-quality score in ``[0, 1]`` and is intentionally
    separate from detector confidence.  ``covariance_m2`` is the XY covariance
    matrix and should be used for safe coverage even when confidence is high.
    """

    evaluated_at_s: float
    source_received_at_s: float
    position_m: np.ndarray
    velocity_mps: np.ndarray
    covariance_m2: np.ndarray
    confidence: float
    observed: bool
    age_s: float
    modes: Mapping[str, float] = field(default_factory=dict)
    entity_id: str = "ball"

    def __post_init__(self) -> None:
        object.__setattr__(self, "position_m", _vec(self.position_m, 3, "position_m"))
        object.__setattr__(self, "velocity_mps", _vec(self.velocity_mps, 3, "velocity_mps"))
        covariance = np.asarray(self.covariance_m2, dtype=np.float32)
        if covariance.shape != (2, 2):
            raise ValueError(f"covariance_m2 must have shape (2, 2), got {covariance.shape}")
        object.__setattr__(self, "covariance_m2", covariance)

    def to_autoframer_ball_message(self, timestamp: float | None = None) -> dict[str, Any]:
        """Return the existing ``BallMessageHandler`` JSON shape.

        The result can replace the original ball body before it is passed to
        ``px-auto-framer``.  Coordinates are converted back to millimetres and
        model metadata is added under ``status`` without changing the top-level
        ``object`` contract.

        Example::

            belief = interpolator.predict(time.monotonic())
            if belief is not None:
                auto_framer.handle_ball_message(
                    belief.to_autoframer_ball_message(time.time())
                )
        """

        covariance6 = np.zeros((6, 6), dtype=np.float64)
        covariance6[:2, :2] = self.covariance_m2
        return {
            "timestamp": float(self.evaluated_at_s if timestamp is None else timestamp),
            "object": [{
                "entity_id": self.entity_id,
                "role": "ball",
                "pose": {"root": (self.position_m * 1000).astype(float).tolist()},
                "status": {
                    "confidence": float(self.confidence),
                    "velocity_mps": self.velocity_mps.astype(float).tolist(),
                    "covariance": {
                        "matrix": covariance6.tolist(),
                        "state_order": ["X", "Y", "Z", "Vx", "Vy", "Vz"],
                    },
                    "observation_kind": "observed" if self.observed else "interpolated",
                    "interpolation_age_s": float(self.age_s),
                    "mode_probabilities": dict(self.modes),
                },
            }],
        }


@dataclass(frozen=True)
class BcamBallObservation:
    """Latest b-cam ball bbox using normalized center coordinates."""

    camera_name: str
    received_at_s: float
    center_xy: np.ndarray
    size_wh: np.ndarray
    confidence: float
    detected: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "center_xy", _vec(self.center_xy, 2, "center_xy"))
        object.__setattr__(self, "size_wh", _vec(self.size_wh, 2, "size_wh"))


@dataclass(frozen=True)
class CameraDynamicsProfile:
    """Measured camera/head response supplied during training and deployment.

    Values describe the closed-loop camera-server response, not raw vendor
    command units. A pre-match characterization run produces this compact
    contract, allowing one camera-conditioned policy to adapt without retraining.
    """

    pan_latency_s: float = .15
    pan_speed_positive_dps: float = 15.0
    pan_speed_negative_dps: float = 15.0
    pan_acceleration_dps2: float = 45.0
    tilt_latency_s: float = .18
    tilt_speed_positive_dps: float = 10.0
    tilt_speed_negative_dps: float = 10.0
    tilt_acceleration_dps2: float = 30.0
    zoom_latency_s: float = .20
    zoom_in_coverage_mps: float = 5.0
    zoom_out_coverage_mps: float = 10.0
    feedback_delay_s: float = .04
    video_delay_s: float = .10
    control_rate_hz: float = 30.0

    def normalized(self) -> np.ndarray:
        """Return the stable 14-value policy tensor representation."""

        return np.asarray([
            self.pan_latency_s/.5,
            self.pan_speed_positive_dps/60,
            self.pan_speed_negative_dps/60,
            self.pan_acceleration_dps2/150,
            self.tilt_latency_s/.5,
            self.tilt_speed_positive_dps/40,
            self.tilt_speed_negative_dps/40,
            self.tilt_acceleration_dps2/120,
            self.zoom_latency_s/.6,
            self.zoom_in_coverage_mps/20,
            self.zoom_out_coverage_mps/25,
            self.feedback_delay_s/.2,
            self.video_delay_s/.35,
            self.control_rate_hz/60,
        ], dtype=np.float32)


@dataclass(frozen=True)
class CameraCalibration:
    """Static camera information always available from calibration."""

    camera_name: str
    world_position_m: np.ndarray
    minimum_coverage_m: float = 16.0
    maximum_coverage_m: float = 76.0
    dynamics: CameraDynamicsProfile = field(default_factory=CameraDynamicsProfile)

    def __post_init__(self) -> None:
        object.__setattr__(self, "world_position_m", _vec(
            self.world_position_m, 3, "world_position_m"))


@dataclass(frozen=True)
class CameraState:
    """Latest actual camera state, distinct from the previous command."""

    target_m: np.ndarray
    coverage_m: float
    target_velocity_mps: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))
    coverage_velocity_mps: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_m", _vec(self.target_m, 3, "target_m"))
        object.__setattr__(self, "target_velocity_mps", _vec(
            self.target_velocity_mps, 2, "target_velocity_mps"))


@dataclass(frozen=True)
class PolicyInput:
    """One 30 Hz learned-autoframer tick using latest asynchronous sensors."""

    evaluated_at_s: float
    ball: BallBelief
    persons: tuple[PersonObservation, ...]
    bcam_ball: BcamBallObservation | None
    calibration: CameraCalibration
    actual_camera: CameraState
    previous_command: CameraState
    baseline_target_m: np.ndarray
    baseline_coverage_m: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "baseline_target_m", _vec(
            self.baseline_target_m, 3, "baseline_target_m"))


@dataclass(frozen=True)
class FramingCommand:
    """Learned autoframer output matching ``CameraTrackingEntity`` semantics."""

    camera_name: str
    target_m: np.ndarray
    coverage_m: float
    evaluated_at_s: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_m", _vec(self.target_m, 3, "target_m"))

    def to_autoframer_camera_message(self, timestamp: float | None = None) -> dict[str, Any]:
        """Serialize for the existing pxframer/camera-server MQ contract.

        ``hfov`` intentionally receives ``coverage_m``.  Although the field name
        suggests degrees, camera-server interprets it as a target-plane diameter
        in metres when ``zoom`` is negative.
        """

        return {
            "timestamp": float(self.evaluated_at_s if timestamp is None else timestamp),
            "camera": [{
                "entity_id": self.camera_name,
                "pose": {"root": (self.target_m * 1000).astype(float).tolist()},
                "hfov": float(self.coverage_m),
                "zoom": -1.0,
            }],
        }
