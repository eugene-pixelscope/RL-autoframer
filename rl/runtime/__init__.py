"""Runtime contracts and policy inference for learned autoframing.

The package intentionally does not import or modify ``px-auto-framer``.  It
mirrors that service's MQ contracts so the trained artifacts can later be
embedded in the C++ service or run in a preprocessing sidecar.
"""

from .contracts import (
    BallBelief,
    BallObservation,
    BcamBallObservation,
    CameraCalibration,
    CameraDynamicsProfile,
    CameraState,
    FramingCommand,
    PersonObservation,
    PolicyInput,
)
from .policy_model import TemporalAutoframerPolicy
from .policy_runtime import FramingPolicyRuntime
from .camera_profile import load_camera_dynamics

__all__ = [
    "BallBelief", "BallObservation", "BcamBallObservation",
    "CameraCalibration", "CameraDynamicsProfile", "CameraState", "FramingCommand", "PersonObservation",
    "PolicyInput", "TemporalAutoframerPolicy", "FramingPolicyRuntime",
    "load_camera_dynamics",
]
