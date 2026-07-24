"""Load the compact camera dynamics profile used by policy inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contracts import CameraDynamicsProfile


def load_camera_dynamics(path: str | Path | None) -> CameraDynamicsProfile:
    """Load a characterization JSON, or return conservative defaults."""

    if path is None:
        return CameraDynamicsProfile()
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    source = data.get("camera_profile", data)
    dynamics = source.get("dynamics", source)
    allowed = CameraDynamicsProfile.__dataclass_fields__.keys()
    values = {name: float(dynamics[name]) for name in allowed if name in dynamics}
    return CameraDynamicsProfile(**values)

