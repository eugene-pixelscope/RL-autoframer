"""Durable JSONL training telemetry independent of the dashboard process."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Mapping


class RunTracker:
    """Write immutable update events plus an atomically replaced latest state."""

    def __init__(self, directory: Path, configuration: Mapping[str, Any]):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.metrics_path = directory / "metrics.jsonl"
        self.latest_path = directory / "latest.json"
        self.started_at = time.time()
        self.monotonic_start = time.monotonic()
        self.smoothed_update_s: float | None = None
        self.metrics_path.write_text("", encoding="utf-8")
        self._atomic_json(directory / "run.json", {
            "status": "running", "started_at": self.started_at,
            "configuration": dict(configuration),
        })
        self._atomic_json(self.latest_path, {
            "status": "initializing", "update": 0,
            "total_updates": int(configuration["updates"]),
        })

    @staticmethod
    def _json_default(value: Any):
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"not JSON serializable: {type(value).__name__}")

    def _atomic_json(self, path: Path, value: Mapping[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(
            value, ensure_ascii=False, indent=2,
            default=self._json_default) + "\n", encoding="utf-8")
        os.replace(temporary, path)

    def record(self, update: int, metrics: Mapping[str, Any]) -> None:
        elapsed = time.monotonic() - self.monotonic_start
        total = int(json.loads((self.directory / "run.json").read_text(
            encoding="utf-8"))["configuration"]["updates"])
        update_s = float(metrics.get("update_seconds", 0) or 0)
        if update_s > 0:
            self.smoothed_update_s = (update_s if self.smoothed_update_s is None else
                                      .2*update_s+.8*self.smoothed_update_s)
        eta = (max(total-update, 0)*self.smoothed_update_s
               if self.smoothed_update_s is not None else 0.0)
        previous = (json.loads(self.latest_path.read_text(encoding="utf-8"))
                    if self.latest_path.is_file() else {})
        carried = {key:value for key,value in previous.items()
                   if key.startswith("eval_") or key.startswith("best_")}
        event = {
            "update": update, "total_updates": total,
            "progress": update / max(total, 1), "elapsed_s": elapsed,
            "eta_s": eta,
            "wall_time": time.time(), **carried, **dict(metrics),
        }
        with self.metrics_path.open("a", encoding="utf-8") as target:
            target.write(json.dumps(event, ensure_ascii=False) + "\n")
            target.flush()
            os.fsync(target.fileno())
        self._atomic_json(self.latest_path, {"status": "running", **event})

    def finish(self, status: str, summary: Mapping[str, Any] | None = None) -> None:
        latest = {}
        if self.latest_path.is_file():
            latest = json.loads(self.latest_path.read_text(encoding="utf-8"))
        value = {**latest, "status": status, "finished_at": time.time()}
        if summary is not None:
            value["summary"] = dict(summary)
        self._atomic_json(self.latest_path, value)
        run = json.loads((self.directory / "run.json").read_text(encoding="utf-8"))
        self._atomic_json(self.directory / "run.json", {
            **run, "status": status, "finished_at": time.time()})
