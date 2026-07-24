#!/usr/bin/env python3
"""Asynchronous virtual b-cam observation model used by training and replay.

World units are metres. Screen coordinates are normalized to [0, 1].  The
module deliberately separates geometric visibility from detector availability:
an in-frustum ball can still be absent because of player occlusion or a bursty
detector dropout.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


BCAM_PERIOD = 1001 / 60000
CONTROL_PERIOD = 1 / 30


@dataclass
class TimingConfig:
    bcam_period: float = BCAM_PERIOD
    sync_offset_s: float = 0.0
    drift_s_per_s: float = 0.0
    jitter_std_s: float = 0.003


@dataclass
class Detection:
    timestamp: float
    visible: bool
    detected: bool
    xywh: tuple[float, float, float, float]
    confidence: float
    occlusion: float


def camera_basis(camera: np.ndarray, target: np.ndarray):
    camera = np.asarray(camera, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    forward = target - camera
    forward /= max(float(np.linalg.norm(forward)), 1e-6)
    world_up = np.asarray([0, 0, 1], np.float32)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-5:
        right = np.asarray([1, 0, 0], np.float32)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward); up /= np.linalg.norm(up)
    return right, up, forward


def project(points: np.ndarray, camera: np.ndarray, target: np.ndarray,
            hfov_deg: float, aspect: float = 16/9):
    """Return normalized xy, depth and validity for N world points."""
    points = np.atleast_2d(points).astype(np.float32)
    right, up, forward = camera_basis(camera, target)
    relative = points - camera
    depth = relative @ forward
    tangent = math.tan(math.radians(hfov_deg) / 2)
    x = .5 + (relative @ right) / np.maximum(depth, 1e-6) / (2*tangent)
    y = .5 - (relative @ up) / np.maximum(depth, 1e-6) / (2*tangent/aspect)
    valid = (depth > 0) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
    return np.stack((x, y), axis=1), depth, valid


def ball_geometry(ball: np.ndarray, people_xy: np.ndarray, camera: np.ndarray,
                  target: np.ndarray, hfov_deg: float, aspect: float = 16/9):
    """Project a 22cm ball and estimate how much nearer players cover it."""
    xy, depth, valid = project(ball[None], camera, target, hfov_deg, aspect)
    tangent = math.tan(math.radians(hfov_deg) / 2)
    diameter = .22 / max(float(depth[0]), 1e-3) / (2*tangent)
    width, height = diameter, diameter * aspect
    occlusion = 0.0
    if len(people_xy) and valid[0]:
        feet = np.c_[people_xy, np.zeros(len(people_xy), np.float32)]
        centers = feet.copy(); centers[:, 2] = .9
        person_xy, person_depth, person_valid = project(
            centers, camera, target, hfov_deg, aspect)
        person_h = 1.8 / np.maximum(person_depth, 1e-3) / (2*tangent/aspect)
        person_w = .55 / np.maximum(person_depth, 1e-3) / (2*tangent)
        dx = np.abs(person_xy[:, 0] - xy[0, 0]) / np.maximum((person_w+width)/2, 1e-6)
        dy = np.abs(person_xy[:, 1] - xy[0, 1]) / np.maximum((person_h+height)/2, 1e-6)
        overlap = np.clip(1-dx, 0, 1) * np.clip(1-dy, 0, 1)
        nearer = person_depth < depth[0]
        if np.any(person_valid & nearer):
            occlusion = float(np.max(overlap[person_valid & nearer]))
    return bool(valid[0]), (float(xy[0, 0]), float(xy[0, 1]),
                            float(width), float(height)), occlusion


class AsyncBcamSensor:
    """59.94Hz clock plus correlated detector dropout state."""
    def __init__(self, timing: TimingConfig, seed: int = 1):
        self.timing = timing; self.rng = np.random.default_rng(seed)
        self.next_sample = 0.0; self.epoch_start = 0.0; self.state = "tracking"
        self.latest: Detection | None = None

    def reset(self, start_time: float):
        self.epoch_start = start_time; self.next_sample = start_time
        self.state = "tracking"; self.latest = None

    def source_time(self, sample_time: float) -> float:
        elapsed = sample_time - self.epoch_start
        jitter = self.rng.normal(0, self.timing.jitter_std_s)
        return sample_time - self.timing.sync_offset_s - elapsed*self.timing.drift_s_per_s + jitter

    def observe(self, timestamp: float, ball: np.ndarray, people_xy: np.ndarray,
                camera: np.ndarray, target: np.ndarray, hfov_deg: float) -> Detection:
        visible, xywh, occlusion = ball_geometry(
            ball, people_xy, camera, target, hfov_deg)
        cx, cy, width, height = xywh
        edge = max(abs(cx-.5), abs(cy-.5))*2
        small = np.clip((.006-max(width, height))/.006, 0, 1)
        weakness = np.clip(.55*occlusion + .25*edge + .35*small, 0, 1)
        # State persistence creates realistic missing bursts instead of iid holes.
        if not visible:
            self.state = "lost"
        elif self.state == "lost":
            self.state = "tracking" if self.rng.random() < .28*(1-weakness) else "lost"
        elif self.rng.random() < .015 + .22*weakness:
            self.state = "lost"
        detected = visible and self.state == "tracking"
        confidence = float(np.clip(.95-.65*weakness+self.rng.normal(0,.05), 0, 1)) if detected else 0.0
        if detected:
            noise = (.0005 + .005*weakness)
            cx += float(self.rng.normal(0, noise)); cy += float(self.rng.normal(0, noise))
        result = Detection(timestamp, visible, detected, (cx,cy,width,height),
                           confidence, occlusion)
        self.latest = result
        return result

    def due_times(self, until: float):
        result = []
        while self.next_sample <= until + 1e-9:
            result.append(self.next_sample); self.next_sample += self.timing.bcam_period
        return result


def randomized_timing(rng: np.random.Generator) -> TimingConfig:
    """Draw one coherent manual-sync/drift condition for an episode."""
    return TimingConfig(
        sync_offset_s=float(rng.uniform(-.15, .15)),
        drift_s_per_s=float(rng.uniform(-3/2496, 3/2496)),
        jitter_std_s=float(rng.uniform(.002, .010)),
    )
