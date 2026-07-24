#!/usr/bin/env python3
"""Index and serve the 0719 t-cam replay as a frame-addressable web simulator."""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def build_index(jsonl: Path, index: Path, field_config: Path) -> None:
    if not jsonl.is_file() or not field_config.is_file():
        raise SystemExit("JSONL or field config not found")
    index.parent.mkdir(parents=True, exist_ok=True)
    temporary = index.with_suffix(index.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()

    connection = sqlite3.connect(temporary)
    connection.executescript(
        """
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        CREATE TABLE events (
          seq INTEGER PRIMARY KEY,
          t REAL NOT NULL,
          rk TEXT NOT NULL,
          offset INTEGER NOT NULL,
          length INTEGER NOT NULL
        );
        CREATE INDEX events_rk_t ON events(rk, t);
        CREATE TABLE ball_points (t REAL NOT NULL, x REAL NOT NULL, y REAL NOT NULL);
        CREATE INDEX ball_points_t ON ball_points(t);
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """
    )

    first_t = last_t = None
    counts = {"ball": 0, "person": 0}
    batch: list[tuple[int, float, str, int, int]] = []
    ball_batch: list[tuple[float, float, float]] = []
    with jsonl.open("rb") as source:
        seq = 0
        while True:
            offset = source.tell()
            line = source.readline()
            if not line:
                break
            try:
                event = json.loads(line)
                t = float(event["t"])
                rk = str(event["rk"])
                if rk not in counts:
                    continue
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
            first_t = t if first_t is None else min(first_t, t)
            last_t = t if last_t is None else max(last_t, t)
            counts[rk] += 1
            batch.append((seq, t, rk, offset, len(line)))
            seq += 1
            if rk == "ball":
                for item in event.get("m", {}).get("object", []):
                    if item.get("role") != "ball":
                        continue
                    root = item.get("pose", {}).get("root", [])
                    if len(root) >= 2:
                        ball_batch.append((t, float(root[0]), float(root[1])))
            if len(batch) >= 5000:
                connection.executemany("INSERT INTO events VALUES (?,?,?,?,?)", batch)
                connection.executemany("INSERT INTO ball_points VALUES (?,?,?)", ball_batch)
                connection.commit()
                print(f"indexed {seq} messages", flush=True)
                batch.clear()
                ball_batch.clear()
    connection.executemany("INSERT INTO events VALUES (?,?,?,?,?)", batch)
    connection.executemany("INSERT INTO ball_points VALUES (?,?,?)", ball_batch)

    config = json.loads(field_config.read_text(encoding="utf-8"))
    positions = config["known_position_set_config"]["name_to_position"]
    xs = [float(point["x"]) for name, point in positions.items() if name.startswith("Soccer")]
    ys = [float(point["y"]) for name, point in positions.items() if name.startswith("Soccer")]
    field = {
        "min_x": min(xs),
        "max_x": max(xs),
        "min_y": min(ys),
        "max_y": max(ys),
        "positions": positions,
    }
    camera_configs = config["camera_manager_config_all"]["name_to_camera_config_all"]
    cameras = {}
    for name, camera in camera_configs.items():
        if name not in {"Goalpost-R", "Replay-L", "Replay-R"}:
            continue
        extrinsic = camera.get("camera_common_config_all", {}).get(
            "extrinsic_config_all", {}
        ).get("config", {})
        if "world_position" in extrinsic and "world_pose" in extrinsic:
            cameras[name] = {
                "world_position": extrinsic["world_position"],
                "world_pose": extrinsic["world_pose"],
                "effective_hfov_angle": extrinsic.get("effective_hfov_angle"),
            }
    metadata = {
        "jsonl": str(jsonl.resolve()),
        "field_config": str(field_config.resolve()),
        "first_t": first_t,
        "last_t": last_t,
        "counts": counts,
        "field": field,
        "cameras": cameras,
    }
    for key, value in metadata.items():
        connection.execute(
            "INSERT INTO metadata VALUES (?,?)", (key, json.dumps(value, ensure_ascii=False))
        )
    connection.commit()
    connection.close()
    temporary.replace(index)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


def load_scene_config(path: Path) -> tuple[dict, dict]:
    config = json.loads(path.read_text(encoding="utf-8"))
    positions = config["known_position_set_config"]["name_to_position"]
    soccer_points = [point for name, point in positions.items() if name.startswith("Soccer")]
    field = {
        "min_x": min(float(point["x"]) for point in soccer_points),
        "max_x": max(float(point["x"]) for point in soccer_points),
        "min_y": min(float(point["y"]) for point in soccer_points),
        "max_y": max(float(point["y"]) for point in soccer_points),
        "positions": positions,
    }
    cameras = {}
    camera_configs = config["camera_manager_config_all"]["name_to_camera_config_all"]
    for name, camera in camera_configs.items():
        if name not in {"Goalpost-R", "Replay-L", "Replay-R"}:
            continue
        extrinsic = camera.get("camera_common_config_all", {}).get(
            "extrinsic_config_all", {}
        ).get("config", {})
        if "world_position" in extrinsic and "world_pose" in extrinsic:
            cameras[name] = {
                "world_position": extrinsic["world_position"],
                "world_pose": extrinsic["world_pose"],
                "effective_hfov_angle": extrinsic.get("effective_hfov_angle"),
            }
    cameras["Test-Center-High"] = {
        "world_position": {"x": 20000.0, "y": -66000.0, "z": 23000.0},
        "world_pose": {"roll": 0.0, "pitch": -7.0, "yaw": 91.0},
        "effective_hfov_angle": 40.0,
    }
    return field, cameras


class SimulatorData:
    def __init__(
        self,
        index: Path,
        field_config: Path | None = None,
        physics_ball_model: Path | None = None,
        framing_trajectory: Path | None = None,
        framing_annotations: Path | None = None,
        framing_preferences: Path | None = None,
        playback_cache: Path | None = None,
    ):
        self.index = index
        self.local = threading.local()
        connection = sqlite3.connect(index)
        rows = connection.execute("SELECT key, value FROM metadata").fetchall()
        connection.close()
        self.metadata = {key: json.loads(value) for key, value in rows}
        self.jsonl_path = Path(self.metadata["jsonl"])
        scene_path = field_config or Path(self.metadata["field_config"])
        field, cameras = load_scene_config(scene_path)
        self.metadata["field_config"] = str(scene_path.resolve())
        self.metadata["field"] = field
        self.metadata["cameras"] = cameras
        self.physics_ball_model = None
        self.framing_trajectory = None
        self.framing_policy = None
        self.framing_trajectories = []
        self.framing_lock = threading.Lock()
        self.framing_annotations = framing_annotations
        self.framing_preferences = framing_preferences
        self.annotation_lock = threading.Lock()
        self.preference_lock = threading.Lock()
        self.playback_cache = None
        if playback_cache:
            import numpy as np
            loaded = np.load(playback_cache)
            self.playback_cache = {key: loaded[key] for key in loaded.files}
            loaded.close()
            self.metadata["playback_cache"] = str(playback_cache.resolve())
        if framing_annotations:
            framing_annotations.parent.mkdir(parents=True, exist_ok=True)
            self.metadata["framing_annotations"] = str(framing_annotations.resolve())
        if framing_preferences:
            framing_preferences.parent.mkdir(parents=True, exist_ok=True)
            self.metadata["framing_preferences"] = str(framing_preferences.resolve())
        if physics_ball_model:
            import torch

            torch.set_num_threads(1)
            self.physics_ball_model = torch.jit.load(
                str(physics_ball_model), map_location="cpu"
            ).eval()
            self.metadata["physics_ball_model"] = str(physics_ball_model.resolve())
        if framing_trajectory:
            paths = framing_trajectory if isinstance(framing_trajectory, list) else [framing_trajectory]
            for path in paths:
                self.load_framing_trajectory(path)

    def load_framing_trajectory(self, path: Path) -> str:
        import numpy as np
        loaded = np.load(path)
        trajectory = {key: loaded[key] for key in loaded.files}
        loaded.close()
        policy = (str(trajectory["policy_name"]) if "policy_name" in trajectory
                  else path.stem.replace("_trajectory", ""))
        with self.framing_lock:
            self.framing_trajectories = [
                item for item in self.framing_trajectories if item[0] != policy]
            self.framing_trajectories.append((policy, trajectory))
            self.framing_policy,self.framing_trajectory=self.framing_trajectories[-1]
            paths=list(self.metadata.get("framing_trajectory", []))
            resolved=str(path.resolve())
            if resolved not in paths:paths.append(resolved)
            self.metadata["framing_trajectory"]=paths
            self.metadata["framing_policies"]=[
                "static","rule",*[item[0] for item in self.framing_trajectories]]
        return policy

    def connection(self) -> sqlite3.Connection:
        if not hasattr(self.local, "connection"):
            uri = f"file:{self.index.resolve()}?mode=ro"
            self.local.connection = sqlite3.connect(uri, uri=True)
        return self.local.connection

    def source(self):
        if not hasattr(self.local, "source"):
            self.local.source = self.jsonl_path.open("rb")
        return self.local.source

    def event_at(self, rk: str, t: float) -> dict | None:
        row = self.connection().execute(
            "SELECT offset, length, t FROM events WHERE rk=? AND t<=? ORDER BY t DESC LIMIT 1",
            (rk, t),
        ).fetchone()
        if row is None:
            return None
        offset, length, event_t = row
        source = self.source()
        source.seek(offset)
        event = json.loads(source.read(length))
        return {"t": event_t, "age_ms": max(0.0, (t - event_t) * 1000), "m": event["m"]}

    def compact_event_at(self, rk: str, t: float) -> dict | None:
        event = self.event_at(rk, t)
        if event is None:
            return None
        key = "object" if rk == "ball" else "person"
        compact = []
        for item in event["m"].get(key, []):
            root = item.get("pose", {}).get("root")
            if not root:
                continue
            value = {"entity_id": item.get("entity_id"), "pose": {"root": root}}
            if rk == "ball":
                value["role"] = item.get("role")
                value["status"] = {"confidence": item.get("status", {}).get("confidence")}
            compact.append(value)
        return {"t": event["t"], "age_ms": event["age_ms"], "m": {key: compact}}

    def state(self, frame: int, fps: float, lite: bool = False) -> dict:
        first_t = float(self.metadata["first_t"])
        last_t = float(self.metadata["last_t"])
        max_frame = max(0, int((last_t - first_t) * fps))
        frame = min(max(frame, 0), max_frame)
        t = first_t + frame / fps
        if lite:
            ball,person=None,None
            if self.playback_cache is not None:
                cache_fps=float(self.playback_cache["fps"]);cache_index=min(len(self.playback_cache["ball_root"])-1,max(0,round(frame*cache_fps/fps)))
                if bool(self.playback_cache["ball_valid"][cache_index]):
                    root=self.playback_cache["ball_root"][cache_index].tolist();ball={"t":t-float(self.playback_cache["ball_age"][cache_index])/1000,"age_ms":float(self.playback_cache["ball_age"][cache_index]),"m":{"object":[{"role":"ball","pose":{"root":root},"status":{"confidence":float(self.playback_cache["ball_confidence"][cache_index])}}]}}
                mask=self.playback_cache["person_mask"][cache_index].astype(bool);roots=self.playback_cache["person_root"][cache_index][mask]
                person={"t":t-float(self.playback_cache["person_age"][cache_index])/1000,"age_ms":float(self.playback_cache["person_age"][cache_index]),"m":{"person":[{"entity_id":int(index),"pose":{"root":root.tolist()}} for index,root in enumerate(roots)]}}
            else:
                ball=self.compact_event_at("ball",t);person=self.compact_event_at("person",t)
            return {
                "frame": frame, "max_frame": max_frame, "fps": fps, "t": t,
                "elapsed": t-first_t, "lite": True,
                "ball": ball, "framing":self.framing_state(frame,fps), "person":person,
            }
        evidence = self.ball_evidence(t)
        history = self.ball_history(t)
        measurement = self.ball_measurement(t, fps)
        model_history = self.ball_model_history(
            t, t - 1 / fps if measurement else None
        )
        prediction = self.physics_ball_prediction(t, model_history)
        if prediction and measurement:
            prediction["measurement_error_m"] = math.hypot(
                prediction["root"][0] - measurement["root"][0],
                prediction["root"][1] - measurement["root"][1],
            ) / 1000
        return {
            "frame": frame,
            "max_frame": max_frame,
            "fps": fps,
            "t": t,
            "elapsed": t - first_t,
            "ball": self.event_at("ball", t),
            "ball_evidence": evidence,
            "ball_motion": self.ball_motion_context(t),
            "ball_history": history,
            "ball_measurement": measurement,
            "physics_ball_prediction": prediction,
            "framing": self.framing_state(frame, fps),
            "person": self.event_at("person", t),
        }

    def framing_state(self, frame: int, fps: float) -> dict | None:
        if not self.framing_trajectories:
            return None
        result = {}
        for trajectory_number,(policy,trajectory) in enumerate(self.framing_trajectories):
            trajectory_fps = float(trajectory["fps"])
        # V4 stores [camera, frame], while older trajectories store [frame].
        # The timeline is always the last axis.
            frame_count = trajectory["rl_hfov"].shape[-1]
            index = min(frame_count - 1, max(0, round(frame * trajectory_fps / fps)))
            names = ([str(item) for item in trajectory["camera_names"]]
                     if "camera_names" in trajectory else ["Goalpost-R"])
            def value(key, camera):
                array = trajectory[key]
                vector = key in {"rule_target", "rl_target", "rl_action", "command_target"}
                return array[camera, index] if array.ndim > (2 if vector else 1) else array[index]
            rule, rl = {}, {}
            for camera, name in enumerate(names):
                rule[name] = {
                    "target": [*(float(item)*1000 for item in value("rule_target",camera)), 0],
                    "hfov": float(value("rule_hfov",camera)),
                    "coverage": float(value("rule_coverage",camera)) if "rule_coverage" in trajectory else None,
                }
                rl[name] = {
                "target": [*(float(item)*1000 for item in value("rl_target",camera)), 0],
                "hfov": float(value("rl_hfov",camera)),
                "coverage": float(value("rl_coverage",camera)) if "rl_coverage" in trajectory else None,
                "action": list(map(float,value("rl_action",camera))),
                "visible": bool(value("rl_visible",camera)),
                "detected_2d": bool(value("bcam_detected",camera)) if "bcam_detected" in trajectory else None,
                "confidence_2d": float(value("bcam_confidence",camera)) if "bcam_confidence" in trajectory else None,
                "command_target": [*(float(item)*1000 for item in value("command_target",camera)),0] if "command_target" in trajectory else None,
                "command_coverage": float(value("command_coverage",camera)) if "command_coverage" in trajectory else None,
                "outside_fraction": float(value("outside_fraction",camera)) if "outside_fraction" in trajectory else None,
                }
            if trajectory_number == 0: result["rule"] = rule
            result[policy] = rl
        return result

    def ball_measurement(self, t: float, fps: float) -> dict | None:
        row = self.connection().execute(
            "SELECT offset,length,t FROM events WHERE rk='ball' AND t>? AND t<=? "
            "ORDER BY t DESC LIMIT 1", (t - 1 / fps, t)
        ).fetchone()
        if not row:
            return None
        offset, length, event_t = row
        source = self.source(); source.seek(offset)
        event = json.loads(source.read(length))
        ball = next(
            (item for item in event.get("m", {}).get("object", [])
             if item.get("role") == "ball"
             and len(item.get("pose", {}).get("root", [])) >= 2), None
        )
        if not ball:
            return None
        status = ball.get("status", {})
        root = ball["pose"]["root"]
        return {
            "t": float(event_t), "root": [root[0], root[1], 0],
            "confidence": status.get("confidence"),
            "candidate_track_id": status.get("candidate_track_id"),
            "segment_id": status.get("segment_id"),
            "observation_kind": status.get("observation_kind"),
        }

    def ball_model_history(
        self, t: float, exclude_at_or_after: float | None = None
    ) -> list[dict]:
        if exclude_at_or_after is None:
            clause, parameters = "t<=?", (t,)
        else:
            clause, parameters = "t<?", (exclude_at_or_after,)
        rows = self.connection().execute(
            f"SELECT offset,length,t FROM events WHERE rk='ball' AND {clause} "
            "ORDER BY t DESC LIMIT 12", parameters
        ).fetchall()
        points = []
        source = self.source()
        for offset, length, event_t in reversed(rows):
            source.seek(offset)
            event = json.loads(source.read(length))
            ball = next(
                (item for item in event.get("m", {}).get("object", [])
                 if item.get("role") == "ball"
                 and len(item.get("pose", {}).get("root", [])) >= 2),
                None,
            )
            if ball:
                points.append({
                    "t": float(event_t),
                    "root": ball["pose"]["root"],
                    "velocity_mps": ball.get("status", {}).get(
                        "velocity_mps", [0, 0, 0]
                    ),
                })
        return points

    def physics_ball_prediction(self, t: float, history: list[dict]) -> dict | None:
        if self.physics_ball_model is None or not history:
            return None
        import torch

        latest = history[-1]
        duration = max(0.0, min(2.0, t - latest["t"]))
        sequence = self.ball_model_tensor(history)
        players, touch = self.player_context_tensor(
            latest["t"], latest["root"], latest["velocity_mps"]
        )
        with torch.inference_mode():
            output = self.physics_ball_model(
                sequence, torch.tensor([[duration]]), players
            ).squeeze(0)
        names = ("stationary", "ground", "inertial", "interaction")
        return {
            "root": [latest["root"][0] + float(output[0]) * 1000,
                     latest["root"][1] + float(output[1]) * 1000, 0],
            "duration": duration, "from": latest["root"],
            "covariance": [[float(output[2]) ** 2,
                            float(output[4] * output[2] * output[3])],
                           [float(output[4] * output[2] * output[3]),
                            float(output[3]) ** 2]],
            "modes": {name: float(output[5 + index])
                      for index, name in enumerate(names)},
            "touch_candidate": touch,
        }

    @staticmethod
    def ball_model_tensor(history: list[dict]):
        import torch

        latest = history[-1]
        sequence = torch.zeros((1, 12, 6), dtype=torch.float32)
        selected = history[-12:]
        start = 12 - len(selected)
        for row, point in enumerate(selected, start):
            sequence[0, row, 0] = (point["root"][0] - latest["root"][0]) / 1000
            sequence[0, row, 1] = (point["root"][1] - latest["root"][1]) / 1000
            sequence[0, row, 2:4] = torch.tensor(point["velocity_mps"][:2])
            sequence[0, row, 4] = point["t"] - latest["t"]
            sequence[0, row, 5] = 1
        return sequence

    def person_snapshot(self, t: float, offset: int = 0) -> tuple[float, dict]:
        row = self.connection().execute(
            "SELECT offset,length,t FROM events WHERE rk='person' AND t<=? "
            "ORDER BY t DESC LIMIT 1 OFFSET ?", (t, offset)
        ).fetchone()
        if not row:
            return 0.0, {}
        byte_offset, length, event_t = row
        source = self.source(); source.seek(byte_offset)
        event = json.loads(source.read(length))
        entities = {}
        for person in event.get("m", {}).get("person", []):
            root = person.get("pose", {}).get("root", [])
            if len(root) >= 2:
                entities[int(person.get("entity_id", -1))] = root
        return float(event_t), entities

    def player_context_tensor(self, t: float, ball_root: list,
                              ball_velocity: list):
        import math
        import torch

        current_t, current = self.person_snapshot(t)
        previous_t, previous = self.person_snapshot(t, 1)
        dt = current_t - previous_t
        candidates = []
        for entity_id, root in current.items():
            dx, dy = (root[0] - ball_root[0]) / 1000, (root[1] - ball_root[1]) / 1000
            distance = math.hypot(dx, dy)
            vx = vy = 0.0
            if dt > 1e-3 and entity_id in previous:
                vx = max(-12.0, min(12.0, (root[0] - previous[entity_id][0]) / 1000 / dt))
                vy = max(-12.0, min(12.0, (root[1] - previous[entity_id][1]) / 1000 / dt))
            radial = ((vx - ball_velocity[0]) * dx +
                      (vy - ball_velocity[1]) * dy) / max(distance, 1e-3)
            candidates.append((distance, entity_id, [dx, dy, vx, vy, distance, radial, 1]))
        candidates.sort(key=lambda item: item[0])
        tensor = torch.zeros((1, 6, 7), dtype=torch.float32)
        for row, (_, _, values) in enumerate(candidates[:6]):
            tensor[0, row] = torch.tensor(values)
        touch = None
        if candidates:
            distance, entity_id, values = candidates[0]
            # A proximity score, reduced when the player is already separating
            # rapidly. It is an observable candidate score, not a touch label.
            score = math.exp(-0.5 * (distance / 1.5) ** 2)
            score *= 1 / (1 + math.exp(max(-20.0, min(20.0, values[5] - 1))))
            touch = {"entity_id": entity_id, "distance_m": distance, "score": score}
        return tensor, touch

    def ball_history(self, t: float, window_sec: float = 1.0) -> list[dict]:
        rows = self.connection().execute(
            "SELECT offset,length,t FROM events WHERE rk='ball' AND t>=? AND t<=? ORDER BY t ASC LIMIT 256",
            (t - window_sec, t),
        ).fetchall()
        points = []
        source = self.source()
        for offset, length, event_t in rows:
            source.seek(offset)
            event = json.loads(source.read(length))
            for item in event.get("m", {}).get("object", []):
                root = item.get("pose", {}).get("root", [])
                if item.get("role") == "ball" and len(root) >= 2:
                    points.append(
                        {
                            "t": float(event_t),
                            "root": root,
                            "velocity_mps": item.get("status", {}).get(
                                "velocity_mps", [0, 0, 0]
                            ),
                        }
                    )
                    break
        return points

    def ball_motion_context(self, t: float) -> dict | None:
        rows = self.connection().execute(
            "SELECT offset,length,t FROM events WHERE rk='ball' AND t<=? ORDER BY t DESC LIMIT 2",
            (t,),
        ).fetchall()
        samples = []
        source = self.source()
        for offset, length, event_t in rows:
            source.seek(offset)
            event = json.loads(source.read(length))
            objects = [
                item for item in event.get("m", {}).get("object", [])
                if item.get("role") == "ball" and len(item.get("pose", {}).get("root", [])) >= 2
            ]
            if not objects:
                continue
            item = objects[0]
            samples.append({
                "t": float(event_t),
                "root": item["pose"]["root"],
                "velocity_mps": item.get("status", {}).get("velocity_mps", [0, 0, 0]),
            })
        if not samples:
            return None
        result = {"latest": samples[0], "previous": samples[1] if len(samples) > 1 else None}
        if len(samples) > 1:
            latest, previous = samples[0], samples[1]
            dt = latest["t"] - previous["t"]
            dx = (latest["root"][0] - previous["root"][0]) / 1000
            dy = (latest["root"][1] - previous["root"][1]) / 1000
            result["dt_sec"] = dt
            result["observed_speed_mps"] = (dx * dx + dy * dy) ** 0.5 / dt if dt > 0 else None
        return result

    def ball_evidence(self, t: float, max_gap_sec: float = 0.15) -> dict | None:
        rows = self.connection().execute(
            "SELECT t FROM events WHERE rk='ball' AND t<=? ORDER BY t DESC LIMIT 512",
            (t,),
        ).fetchall()
        if not rows:
            return None
        latest = float(rows[0][0])
        oldest = latest
        previous = latest
        samples = 1
        for (event_t,) in rows[1:]:
            event_t = float(event_t)
            if previous - event_t > max_gap_sec:
                break
            oldest = event_t
            previous = event_t
            samples += 1
        return {
            "latest_t": latest,
            "age_ms": max(0.0, (t - latest) * 1000),
            "streak_ms": max(0.0, (latest - oldest) * 1000),
            "samples": samples,
            "max_gap_ms": max_gap_sec * 1000,
        }

    def heatmap(self, start: float, end: float, bins_x: int, bins_y: int) -> dict:
        field = self.metadata["field"]
        min_x, max_x = field["min_x"], field["max_x"]
        min_y, max_y = field["min_y"], field["max_y"]
        grid = [0] * (bins_x * bins_y)
        rows = self.connection().execute(
            "SELECT x,y FROM ball_points WHERE t>=? AND t<=?", (start, end)
        )
        count = 0
        for x, y in rows:
            ix = min(bins_x - 1, max(0, int((x - min_x) / (max_x - min_x) * bins_x)))
            iy = min(bins_y - 1, max(0, int((y - min_y) / (max_y - min_y) * bins_y)))
            grid[iy * bins_x + ix] += 1
            count += 1
        return {"width": bins_x, "height": bins_y, "count": count, "values": grid}

    def ball_gaps(self, minimum_gap: float = 0.15) -> dict:
        first_t = float(self.metadata["first_t"])
        rows = self.connection().execute(
            "SELECT t FROM events WHERE rk='ball' ORDER BY t"
        ).fetchall()
        gaps = []
        for previous, current in zip(rows, rows[1:]):
            start, end = float(previous[0]), float(current[0])
            if end - start > minimum_gap:
                gaps.append(
                    {
                        "start": start - first_t,
                        "end": end - first_t,
                        "duration": end - start,
                    }
                )
        return {"minimum_gap": minimum_gap, "count": len(gaps), "gaps": gaps}

    def ball_missing_frames(self, fps: float) -> dict:
        first_t = float(self.metadata["first_t"])
        last_t = float(self.metadata["last_t"])
        max_frame = max(0, int((last_t - first_t) * fps))
        present = bytearray(max_frame + 1)
        for (timestamp,) in self.connection().execute(
            "SELECT DISTINCT t FROM ball_points ORDER BY t"
        ):
            # A frame at first_t + frame/fps may only use observations whose
            # timestamp is not later than that frame.  Flooring assigned an
            # observation at (for example) frame 46322.67 to frame 46322,
            # making the UI drop its missing-state prediction one frame early.
            frame = math.ceil((float(timestamp) - first_t) * fps - 1e-9)
            if 0 <= frame <= max_frame:
                present[frame] = 1
        missing = [frame for frame, value in enumerate(present) if not value]
        return {
            "fps": fps,
            "max_frame": max_frame,
            "missing_count": len(missing),
            "missing_frames": missing,
        }

    def ball_sparse_intervals(
        self, window: float = 2.0, step: float = 0.5, minimum_count: int = 20
    ) -> dict:
        first_t = float(self.metadata["first_t"])
        last_t = float(self.metadata["last_t"])
        times = [
            float(row[0])
            for row in self.connection().execute(
                "SELECT DISTINCT t FROM ball_points ORDER BY t"
            )
        ]
        intervals = []
        left = right = 0
        timestamp = first_t
        active = None
        while timestamp < last_t:
            while left < len(times) and times[left] < timestamp:
                left += 1
            right = max(right, left)
            while right < len(times) and times[right] < timestamp + window:
                right += 1
            count = right - left
            if count < minimum_count:
                end = min(last_t, timestamp + window)
                if active is None:
                    active = {
                        "start": timestamp - first_t,
                        "end": end - first_t,
                        "minimum_count": count,
                    }
                else:
                    active["end"] = end - first_t
                    active["minimum_count"] = min(active["minimum_count"], count)
            elif active is not None:
                intervals.append(active)
                active = None
            timestamp += step
        if active is not None:
            intervals.append(active)
        merged = []
        for interval in intervals:
            if merged and interval["start"] <= merged[-1]["end"] + step:
                merged[-1]["end"] = max(merged[-1]["end"], interval["end"])
                merged[-1]["minimum_count"] = min(
                    merged[-1]["minimum_count"], interval["minimum_count"]
                )
            else:
                merged.append(interval)
        return {
            "window": window,
            "step": step,
            "minimum_count": minimum_count,
            "count": len(merged),
            "intervals": merged,
        }


class TrajectoryManager:
    """Generate and hot-load recurrent policy trajectories in the background."""

    def __init__(self, data: SimulatorData, run_dir: Path | None, bcam: Path | None,
                 sync: Path | None, field_config: Path | None,
                 physics_model: Path | None):
        self.data,self.run_root,self.bcam,self.sync=data,run_dir,bcam,sync
        self.field_config,self.physics_model=field_config,physics_model
        self.lock=threading.Lock()
        self.run_dir=None
        self.jobs={name:{"status":"idle","variant":name} for name in ("final","best")}
        self._activate_latest()

    def _latest_run(self) -> Path | None:
        if self.run_root is None:return None
        root=(self.run_root.parent if (self.run_root/"run.json").is_file()
              else self.run_root)
        candidates=([root] if (root/"run.json").is_file() else [])
        if root.is_dir():
            candidates.extend(path for path in root.iterdir()
                              if path.is_dir() and (path/"run.json").is_file())
        completed=[]
        for path in candidates:
            latest=path/"latest.json"
            try:
                value=json.loads(latest.read_text(encoding="utf-8"))
                if value.get("status")=="completed":completed.append((latest.stat().st_mtime,path))
            except (OSError,ValueError,TypeError):pass
        return max(completed,default=(0,None),key=lambda item:item[0])[1]

    def _activate_latest(self):
        latest=self._latest_run()
        if latest is None or latest==self.run_dir:return
        jobs={name:{"status":"idle","variant":name} for name in ("final","best")}
        for variant in ("final","best"):
            existing=latest/"trajectories"/f"recurrent_{variant}_trajectory.npz"
            if existing.is_file():
                policy=self.data.load_framing_trajectory(existing)
                jobs[variant].update(status="completed",message="available in simulator",
                                     policy=policy,output=str(existing))
        with self.lock:self.run_dir,self.jobs=latest,jobs

    def active_run(self):
        self._activate_latest()
        if self.run_dir is None:return None
        return {"id":self.run_dir.name,"label":self.run_dir.name.removeprefix(
            "autoframer-recurrent-").removesuffix("-training").upper()}

    def snapshot(self):
        self._activate_latest()
        with self.lock:return {key:dict(value) for key,value in self.jobs.items()}

    def start(self, variant: str):
        if variant not in self.jobs:raise ValueError("variant must be final or best")
        self._activate_latest()
        if not all((self.run_dir,self.bcam,self.sync,self.field_config,self.physics_model)):
            raise ValueError("server requires --training-run-dir --bcam --sync --field-config and --physics-ball-model")
        with self.lock:
            if self.jobs[variant]["status"]=="running":raise ValueError(f"{variant} generation is already running")
            self.jobs[variant]={"status":"running","variant":variant,"message":"preparing model"}
        threading.Thread(target=self._run,args=(variant,self.run_dir),daemon=True).start()

    def _set(self, variant, **values):
        with self.lock:self.jobs[variant].update(values)

    def _process(self, variant, command):
        process=subprocess.Popen(command,cwd=Path(__file__).parents[1],text=True,
                                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        assert process.stdout
        for line in process.stdout:
            self._set(variant,message=line.strip())
        if process.wait()!=0:raise RuntimeError(self.jobs[variant].get("message","command failed"))

    def _run(self, variant: str, run_dir: Path):
        try:
            run=json.loads((run_dir/"run.json").read_text(encoding="utf-8"))
            final_model=Path(run["configuration"]["output"])
            model=final_model
            if variant=="best":
                model=final_model.with_name(final_model.stem+"_best.pt")
                self._process(variant,[sys.executable,"rl/training/export_checkpoint_actor.py",
                    "--checkpoint",str(run_dir/"checkpoints"/"best.pt"),"--output",str(model)])
            output=run_dir/"trajectories"/f"recurrent_{variant}_trajectory.npz"
            output.parent.mkdir(parents=True,exist_ok=True)
            policy_prefix=run_dir.name.removeprefix("autoframer-recurrent-").removesuffix("-training")
            command=[sys.executable,"simulator/generate_framing_trajectory.py",
                "--index",str(self.data.index),"--field-config",str(self.field_config),
                "--bcam",str(self.bcam),"--sync",str(self.sync),
                "--physics-ball-model",str(self.physics_model),"--include-test-camera",
                "--model",str(model),"--policy-name",f"{policy_prefix}_{variant}",
                "--output",str(output)]
            self._process(variant,command)
            policy=self.data.load_framing_trajectory(output)
            self._set(variant,status="completed",message="available in simulator",
                      policy=policy,output=str(output),finished_at=datetime.now(timezone.utc).isoformat())
        except Exception as error:
            self._set(variant,status="failed",message=str(error))


def make_handler(data: SimulatorData, web_root: Path, training_web_root: Path,
                 training_run_dir: Path | None = None,
                 trajectory_manager: TrajectoryManager | None = None):
    def training_runs() -> list[dict]:
        """Discover tracking runs without requiring a server restart.

        A historically configured concrete run directory is treated as a hint:
        its siblings are scanned as well.  Passing ``output/rl`` directly also
        works and is the preferred form for new installations.
        """
        if training_run_dir is None:
            return []
        root = (training_run_dir.parent
                if (training_run_dir / "run.json").is_file()
                else training_run_dir)
        candidates = [root] if (root / "run.json").is_file() else []
        if root.is_dir():
            candidates.extend(path for path in root.iterdir()
                              if path.is_dir() and (path / "run.json").is_file())
        discovered = []
        for path in dict.fromkeys(candidates):
            try:
                run = json.loads((path / "run.json").read_text(encoding="utf-8"))
                latest_path = path / "latest.json"
                latest = (json.loads(latest_path.read_text(encoding="utf-8"))
                          if latest_path.is_file() else {})
                updated = max((source.stat().st_mtime for source in
                               (path / "run.json", latest_path) if source.is_file()),
                              default=0)
                discovered.append({
                    "id": path.name,
                    "path": path,
                    "model": run.get("configuration", {}).get("model", path.name),
                    "status": latest.get("status", run.get("status", "unknown")),
                    "update": latest.get("update", 0),
                    "total_updates": latest.get("total_updates",
                                                  run.get("configuration", {}).get("updates", 0)),
                    "updated_at": updated,
                })
            except (OSError, ValueError, TypeError):
                continue
        return sorted(discovered, key=lambda item: item["updated_at"], reverse=True)

    def selected_training_run(query: dict) -> Path | None:
        runs = training_runs()
        requested = query.get("run", [""])[0]
        for item in runs:
            if item["id"] == requested:
                return item["path"]
        return runs[0]["path"] if runs else None

    class Handler(BaseHTTPRequestHandler):
        def json_response(self, value: object, status: int = 200) -> None:
            body = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            request = urlparse(self.path)
            query = parse_qs(request.query)
            if request.path == "/api/meta":
                first_t = float(data.metadata["first_t"])
                last_t = float(data.metadata["last_t"])
                self.json_response({**data.metadata, "duration": last_t - first_t})
                return
            if request.path == "/api/training/runs":
                runs = training_runs()
                self.json_response({
                    "default": runs[0]["id"] if runs else None,
                    "runs": [{key:value for key,value in item.items() if key != "path"}
                             for item in runs],
                })
                return
            if request.path in {"/api/run", "/api/training/run"}:
                selected = selected_training_run(query)
                values = {}
                for name in ("run.json", "latest.json"):
                    source = selected / name if selected else None
                    values[name[:-5]] = (json.loads(source.read_text(encoding="utf-8"))
                                           if source and source.is_file() else {})
                values["selected_run"] = selected.name if selected else None
                self.json_response(values)
                return
            if request.path in {"/api/metrics", "/api/training/metrics"}:
                selected = selected_training_run(query)
                source = selected / "metrics.jsonl" if selected else None
                rows = [] if not source or not source.is_file() else [
                    json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
                self.json_response(rows)
                return
            if request.path == "/api/training/trajectories":
                self.json_response({
                    "jobs":trajectory_manager.snapshot() if trajectory_manager else {},
                    "active_run":trajectory_manager.active_run() if trajectory_manager else None,
                    "available":data.metadata.get("framing_policies",["static","rule"]),
                })
                return
            if request.path == "/api/state":
                try:
                    frame = int(query.get("frame", ["0"])[0])
                    fps = float(query.get("fps", ["30"])[0])
                    if fps <= 0 or fps > 120:
                        raise ValueError
                except ValueError:
                    self.json_response({"error": "invalid frame or fps"}, 400)
                    return
                lite = query.get("lite", ["0"])[0].lower() in {"1", "true", "yes"}
                self.json_response(data.state(frame, fps, lite=lite))
                return
            if request.path == "/api/playback-window":
                try:
                    start = int(query.get("start", ["0"])[0])
                    count = max(1, min(300, int(query.get("count", ["120"])[0])))
                    fps = float(query.get("fps", ["30"])[0])
                    if fps <= 0 or fps > 120:
                        raise ValueError
                except ValueError:
                    self.json_response({"error": "invalid playback window"}, 400)
                    return
                frames = [data.state(start + offset, fps, lite=True) for offset in range(count)]
                self.json_response({"start": start, "count": len(frames), "frames": frames})
                return
            if request.path == "/api/heatmap":
                try:
                    first_t = float(data.metadata["first_t"])
                    last_t = float(data.metadata["last_t"])
                    start = float(query.get("start", [str(first_t)])[0])
                    end = float(query.get("end", [str(last_t)])[0])
                    bins_x = min(420, max(32, int(query.get("width", ["210"])[0])))
                    bins_y = min(272, max(20, int(query.get("height", ["136"])[0])))
                except ValueError:
                    self.json_response({"error": "invalid heatmap parameters"}, 400)
                    return
                self.json_response(data.heatmap(start, end, bins_x, bins_y))
                return
            if request.path == "/api/ball-gaps":
                try:
                    minimum_gap = max(
                        0.05, min(10.0, float(query.get("minimum", ["0.15"])[0]))
                    )
                except ValueError:
                    self.json_response({"error": "invalid minimum gap"}, 400)
                    return
                self.json_response(data.ball_gaps(minimum_gap))
                return
            if request.path == "/api/ball-missing-frames":
                try:
                    fps = float(query.get("fps", ["30"])[0])
                    if fps <= 0 or fps > 120:
                        raise ValueError
                except ValueError:
                    self.json_response({"error": "invalid fps"}, 400)
                    return
                self.json_response(data.ball_missing_frames(fps))
                return
            if request.path == "/api/ball-sparse-intervals":
                try:
                    window = max(0.5, min(10.0, float(query.get("window", ["2"])[0])))
                    step = max(0.1, min(window, float(query.get("step", ["0.5"])[0])))
                    minimum_count = max(1, int(query.get("minimum_count", ["20"])[0]))
                except ValueError:
                    self.json_response({"error": "invalid sparse interval parameters"}, 400)
                    return
                self.json_response(
                    data.ball_sparse_intervals(window, step, minimum_count)
                )
                return
            if request.path == "/api/framing-annotations":
                records = []
                if data.framing_annotations and data.framing_annotations.is_file():
                    with data.annotation_lock:
                        for line in data.framing_annotations.read_text(encoding="utf-8").splitlines():
                            try:
                                record = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(record, dict):
                                records.append(record)
                self.json_response({"count": len(records), "annotations": records})
                return
            if request.path == "/api/framing-preferences":
                records = []
                if data.framing_preferences and data.framing_preferences.is_file():
                    with data.preference_lock:
                        for line in data.framing_preferences.read_text(encoding="utf-8").splitlines():
                            try:
                                record = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(record, dict):
                                records.append(record)
                usable_count = sum(record.get("choice") != "skip" for record in records)
                self.json_response({"count": len(records), "usable_count": usable_count, "preferences": records})
                return

            if request.path == "/training":
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", "/training/")
                self.end_headers()
                return
            if request.path.startswith("/training/"):
                root = training_web_root
                relative = request.path.removeprefix("/training/") or "index.html"
            else:
                root = web_root
                relative = "index.html" if request.path == "/" else request.path.lstrip("/")
            target = (root / relative).resolve()
            if root.resolve() not in target.parents and target != root.resolve():
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            if not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            body = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            request = urlparse(self.path)
            if request.path == "/api/training/trajectories":
                if trajectory_manager is None:
                    self.json_response({"error":"trajectory manager is disabled"},409);return
                try:
                    length=int(self.headers.get("Content-Length","0"))
                    value=json.loads(self.rfile.read(length))
                    trajectory_manager.start(str(value["variant"]))
                except (KeyError,ValueError,json.JSONDecodeError) as error:
                    self.json_response({"error":str(error)},400);return
                self.json_response({"started":True,"variant":value["variant"]},202);return
            if request.path == "/api/framing-preferences":
                if data.framing_preferences is None:
                    self.json_response({"error": "preference output is disabled"}, 409)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > 65536:
                        raise ValueError("invalid content length")
                    value = json.loads(self.rfile.read(length))
                    if not isinstance(value, dict):
                        raise ValueError("JSON object required")
                    camera = str(value["camera"])
                    if camera not in data.metadata.get("cameras", {}):
                        raise ValueError("unknown camera")
                    start_frame = int(value["start_frame"])
                    end_frame = int(value["end_frame"])
                    fps = float(value.get("fps", 30))
                    candidate_a = str(value["candidate_a"])
                    candidate_b = str(value["candidate_b"])
                    available = set(data.metadata.get("framing_policies", []))
                    if candidate_a not in available or candidate_b not in available or candidate_a == candidate_b:
                        raise ValueError("invalid candidates")
                    choice = str(value["choice"])
                    if choice not in {"a", "b", "tie", "both_bad", "skip"}:
                        raise ValueError("invalid choice")
                    if start_frame < 0 or end_frame <= start_frame or fps <= 0 or fps > 120:
                        raise ValueError("invalid clip range")
                    raw_reasons = value.get("reasons", [])
                    if not isinstance(raw_reasons, list):
                        raise ValueError("reasons must be a list")
                    allowed_reasons = {
                        "ball_lost", "outside_field", "bad_margin", "too_tight",
                        "too_wide", "abrupt_motion", "frequent_zoom",
                    }
                    reasons = [str(item) for item in raw_reasons if str(item) in allowed_reasons]
                    record = {
                        "format": "framing_preference.v1",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "camera": camera,
                        "field_config": data.metadata.get("field_config"),
                        "start_frame": start_frame,
                        "end_frame": end_frame,
                        "fps": fps,
                        "start_sec": start_frame / fps,
                        "end_sec": end_frame / fps,
                        "candidate_a": candidate_a,
                        "candidate_b": candidate_b,
                        "choice": choice,
                        "preferred": candidate_a if choice == "a" else candidate_b if choice == "b" else None,
                        "reasons": reasons,
                        "note": str(value.get("note", ""))[:500],
                    }
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                    self.json_response({"error": str(error)}, 400)
                    return
                line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                with data.preference_lock:
                    with data.framing_preferences.open("a", encoding="utf-8") as target:
                        target.write(line)
                self.json_response({"saved": True, "record": record}, 201)
                return
            if request.path != "/api/framing-annotations":
                self.json_response({"error": "not found"}, 404)
                return
            if data.framing_annotations is None:
                self.json_response({"error": "annotation output is disabled"}, 409)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 65536:
                    raise ValueError("invalid content length")
                value = json.loads(self.rfile.read(length))
                if not isinstance(value, dict):
                    raise ValueError("JSON object required")
                camera = value.get("camera")
                if camera not in data.metadata.get("cameras", {}):
                    raise ValueError("unknown camera")
                frame = int(value["frame"])
                fps = float(value.get("fps", 30))
                current = value["current"]
                desired = value["desired"]
                for item in (current, desired):
                    target = item["target_xy"]
                    hfov = float(item["hfov"])
                    if len(target) != 2 or not all(math.isfinite(float(v)) for v in target):
                        raise ValueError("invalid target")
                    if not 18 <= hfov <= 75:
                        raise ValueError("invalid hfov")
                if frame < 0 or fps <= 0 or fps > 120:
                    raise ValueError("invalid frame or fps")
                record = {
                    "frame": frame,
                    "fps": fps,
                    "elapsed_sec": frame / fps,
                    "camera": camera,
                    "policy": str(value.get("policy", "unknown")),
                    "current": current,
                    "desired": desired,
                    "reason": str(value.get("reason", "unspecified"))[:80],
                    "note": str(value.get("note", ""))[:500],
                }
                correction = value.get("correction")
                timing = value.get("timing")
                if correction is not None:
                    pan_delta = float(correction["pan_delta_deg"])
                    hfov_delta = float(correction.get("hfov_delta_deg", 0))
                    screen_x = float(correction.get("screen_x", 0))
                    if not all(math.isfinite(v) for v in (pan_delta, hfov_delta, screen_x)):
                        raise ValueError("invalid correction")
                    record["correction"] = {
                        "pan_delta_deg": max(-35, min(35, pan_delta)),
                        "hfov_delta_deg": max(-30, min(30, hfov_delta)),
                        "screen_x": max(-1, min(1, screen_x)),
                    }
                if timing is not None:
                    transition = float(timing.get("transition_sec", 1))
                    hold = float(timing.get("hold_sec", 2))
                    release = float(timing.get("release_sec", 1.5))
                    if not all(math.isfinite(v) for v in (transition, hold, release)):
                        raise ValueError("invalid timing")
                    record["timing"] = {
                        "transition_sec": max(.2, min(5, transition)),
                        "hold_sec": max(0, min(10, hold)),
                        "release_sec": max(.2, min(5, release)),
                    }
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                self.json_response({"error": str(error)}, 400)
                return
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            with data.annotation_lock:
                with data.framing_annotations.open("a", encoding="utf-8") as target:
                    target.write(line)
            self.json_response({"saved": True, "record": record}, 201)

        def do_DELETE(self) -> None:
            request = urlparse(self.path)
            if request.path != "/api/framing-annotations" or data.framing_annotations is None:
                self.json_response({"error": "not found"}, 404)
                return
            camera = parse_qs(request.query).get("camera", [""])[0]
            with data.annotation_lock:
                if not data.framing_annotations.is_file():
                    self.json_response({"error": "no annotations"}, 404)
                    return
                lines = data.framing_annotations.read_text(encoding="utf-8").splitlines()
                removed = None
                for index in range(len(lines)-1, -1, -1):
                    try:
                        record = json.loads(lines[index])
                    except json.JSONDecodeError:
                        continue
                    if record.get("camera") == camera and record.get("correction"):
                        removed = record; lines.pop(index); break
                if removed is None:
                    self.json_response({"error": "no correction for camera"}, 404)
                    return
                temporary = data.framing_annotations.with_suffix(
                    data.framing_annotations.suffix + ".tmp")
                temporary.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                temporary.replace(data.framing_annotations)
            self.json_response({"deleted": True, "record": removed})

        def log_message(self, message: str, *args: object) -> None:
            print(f"{self.address_string()} - {message % args}")

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    index_parser = subparsers.add_parser("index")
    index_parser.add_argument("jsonl", type=Path)
    index_parser.add_argument("--index", type=Path, required=True)
    index_parser.add_argument("--field-config", type=Path, required=True)
    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument("--index", type=Path, required=True)
    serve_parser.add_argument("--field-config", type=Path)
    serve_parser.add_argument("--physics-ball-model", type=Path)
    serve_parser.add_argument("--bcam", type=Path,
                              help="2D detection JSONL used by click-to-generate trajectories")
    serve_parser.add_argument("--sync", type=Path,
                              help="b-cam/t-cam sync manifest used by trajectory generation")
    serve_parser.add_argument("--framing-trajectory", type=Path, action="append")
    serve_parser.add_argument("--playback-cache", type=Path)
    serve_parser.add_argument(
        "--training-run-dir", type=Path,
        help="RL tracking directory exposed at /training/",
    )
    serve_parser.add_argument(
        "--framing-annotations", type=Path,
        default=Path("output/tcam/framing_corrections.jsonl"),
    )
    serve_parser.add_argument(
        "--framing-preferences", type=Path,
        default=Path("output/tcam/framing_preferences.jsonl"),
    )
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()

    if args.command == "index":
        build_index(args.jsonl, args.index, args.field_config)
        return 0
    data = SimulatorData(
        args.index, args.field_config, args.physics_ball_model,
        args.framing_trajectory, args.framing_annotations, args.framing_preferences,
        args.playback_cache,
    )
    web_root = Path(__file__).resolve().parents[1] / "web" / "tcam"
    training_web_root = Path(__file__).resolve().parents[1] / "rl" / "tracking" / "web"
    trajectory_manager=TrajectoryManager(
        data,args.training_run_dir,args.bcam,args.sync,args.field_config,
        args.physics_ball_model)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(
        data,web_root,training_web_root,args.training_run_dir,trajectory_manager))
    print(f"t-cam simulator: http://{args.host}:{args.port}")
    print(f"training dashboard: http://{args.host}:{args.port}/training/")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
