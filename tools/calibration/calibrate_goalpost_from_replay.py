#!/usr/bin/env python3
"""Calibrate an anchor camera pose/FOV from synchronized 2D/field-plane ball data."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path

import cv2
import numpy as np


def load_detections(path: Path, minimum_confidence: float) -> dict[int, list[tuple[float, float]]]:
    result: dict[int, list[tuple[float, float]]] = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            event = json.loads(line)
            centers = []
            for item in event.get("object", []):
                if item.get("role") != "ball":
                    continue
                if float(item.get("status", {}).get("confidence", 0)) < minimum_confidence:
                    continue
                xywh = item.get("bbox", {}).get("xywh_px", [])
                if len(xywh) >= 2:
                    centers.append((float(xywh[0]), float(xywh[1])))
            if centers:
                result[int(event["frame_no"])] = centers
    return result


class BallReader:
    def __init__(self, index: Path):
        self.connection = sqlite3.connect(index)
        metadata = dict(self.connection.execute("SELECT key,value FROM metadata"))
        self.source = Path(json.loads(metadata["jsonl"])).open("rb")

    def nearest(self, timestamp: float, tolerance: float = 0.05) -> tuple[float, float] | None:
        row = self.connection.execute(
            "SELECT offset,length,t FROM events WHERE rk='ball' ORDER BY abs(t-?) LIMIT 1",
            (timestamp,),
        ).fetchone()
        if row is None or abs(float(row[2]) - timestamp) > tolerance:
            return None
        self.source.seek(row[0])
        event = json.loads(self.source.read(row[1]))
        for item in event.get("m", {}).get("object", []):
            root = item.get("pose", {}).get("root", [])
            if item.get("role") == "ball" and len(root) >= 2:
                return float(root[0]) / 1000, float(root[1]) / 1000
        return None


def frame_gray(capture: cv2.VideoCapture, frame: int, size: tuple[int, int]) -> np.ndarray | None:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = capture.read()
    if not ok:
        return None
    return cv2.cvtColor(cv2.resize(image, size), cv2.COLOR_BGR2GRAY)


def rotation_for_focal(
    focal: float, world: np.ndarray, image: np.ndarray, camera_center: np.ndarray
) -> tuple[np.ndarray, float]:
    world_rays = world - camera_center
    world_rays /= np.linalg.norm(world_rays, axis=1, keepdims=True)
    camera_rays = np.column_stack(
        ((image[:, 0] - 960) / focal, (image[:, 1] - 540) / focal, np.ones(len(image)))
    )
    camera_rays /= np.linalg.norm(camera_rays, axis=1, keepdims=True)
    covariance = camera_rays.T @ world_rays
    u, _, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    camera_points = (rotation @ (world - camera_center).T).T
    projected = np.column_stack(
        (960 + focal * camera_points[:, 0] / camera_points[:, 2],
         540 + focal * camera_points[:, 1] / camera_points[:, 2])
    )
    error = float(np.median(np.linalg.norm(projected - image, axis=1)))
    return rotation, error


def optimize_pose(world_xy: np.ndarray, image: np.ndarray, camera_center: np.ndarray):
    world = np.column_stack((world_xy, np.zeros(len(world_xy))))
    best = None
    for focal in np.geomspace(700, 12000, 500):
        rotation, error = rotation_for_focal(float(focal), world, image, camera_center)
        if best is None or error < best[0]:
            best = (error, float(focal), rotation)
    assert best is not None
    low, high = best[1] / 1.08, best[1] * 1.08
    for _ in range(5):
        for focal in np.linspace(low, high, 120):
            rotation, error = rotation_for_focal(float(focal), world, image, camera_center)
            if error < best[0]:
                best = (error, float(focal), rotation)
        low, high = best[1] / 1.015, best[1] * 1.015
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", default="Goalpost-R")
    parser.add_argument("--anchor-video-frame", type=int, default=517)
    parser.add_argument("--anchor-tcam-t", type=float, default=1784611010.234)
    parser.add_argument("--duration", type=float, default=120)
    parser.add_argument("--sample-step", type=int, default=15)
    parser.add_argument("--minimum-confidence", type=float, default=0.25)
    args = parser.parse_args()

    fps = 60000 / 1001
    detections = load_detections(args.detections, args.minimum_confidence)
    balls = BallReader(args.index)
    capture = cv2.VideoCapture(str(args.video))
    orb = cv2.ORB_create(nfeatures=3000, fastThreshold=12)
    reference = frame_gray(capture, args.anchor_video_frame, (960, 540))
    if reference is None:
        raise SystemExit("could not read anchor frame")
    reference_keypoints, reference_descriptors = orb.detectAndCompute(reference, None)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    world_candidates, image_candidates = [], []
    last_frame = min(int(args.duration * fps), int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
    for frame in range(0, last_frame + 1, args.sample_step):
        centers = detections.get(frame)
        if not centers:
            continue
        timestamp = args.anchor_tcam_t + (frame - args.anchor_video_frame) / fps
        field_point = balls.nearest(timestamp)
        if field_point is None:
            continue
        if frame == args.anchor_video_frame:
            homography = np.eye(3)
        else:
            gray = frame_gray(capture, frame, (960, 540))
            if gray is None:
                continue
            keypoints, descriptors = orb.detectAndCompute(gray, None)
            if descriptors is None:
                continue
            matches = matcher.knnMatch(descriptors, reference_descriptors, k=2)
            good = [first for first, second in matches if first.distance < 0.7 * second.distance]
            if len(good) < 35:
                continue
            source = np.float32([keypoints[item.queryIdx].pt for item in good])
            target = np.float32([reference_keypoints[item.trainIdx].pt for item in good])
            homography, inliers = cv2.findHomography(source, target, cv2.RANSAC, 2.5)
            if homography is None or int(inliers.sum()) < 28:
                continue
        for center in centers:
            point = np.float32([[[center[0] / 2, center[1] / 2]]])
            aligned = cv2.perspectiveTransform(point, homography)[0, 0] * 2
            world_candidates.append(field_point)
            image_candidates.append(aligned)

    world_candidates = np.asarray(world_candidates, dtype=np.float64)
    image_candidates = np.asarray(image_candidates, dtype=np.float64)
    homography, inliers = cv2.findHomography(world_candidates, image_candidates, cv2.RANSAC, 12)
    if homography is None:
        raise SystemExit("not enough consistent synchronized correspondences")
    selected = inliers.ravel().astype(bool)
    world_xy, image = world_candidates[selected], image_candidates[selected]
    if len(world_xy) < 12:
        raise SystemExit(f"too few calibration inliers: {len(world_xy)}")
    print(
        json.dumps(
            {
                "candidate_count": len(world_candidates),
                "inlier_count": len(world_xy),
                "world_min": world_xy.min(axis=0).tolist(),
                "world_max": world_xy.max(axis=0).tolist(),
                "image_min": image.min(axis=0).tolist(),
                "image_max": image.max(axis=0).tolist(),
                "homography": homography.tolist(),
            },
            indent=2,
        )
    )

    config = json.loads(args.config.read_text(encoding="utf-8"))
    camera = config["camera_manager_config_all"]["name_to_camera_config_all"][args.camera]
    extrinsic = camera["camera_common_config_all"]["extrinsic_config_all"]["config"]
    position = extrinsic["world_position"]
    configured_center = np.array(
        [position["x"], position["y"], position["z"]], dtype=float
    ) / 1000
    center_candidates = [
        configured_center,
        configured_center * np.array([-1, 1, 1]),
        configured_center * np.array([1, -1, 1]),
        configured_center * np.array([-1, -1, 1]),
    ]
    solutions = []
    for candidate in center_candidates:
        candidate_error, candidate_focal, candidate_rotation = optimize_pose(
            world_xy, image, candidate
        )
        solutions.append(
            (candidate_error, candidate_focal, candidate_rotation, candidate)
        )
    error, focal, rotation, center = min(solutions, key=lambda item: item[0])
    forward = rotation.T @ np.array([0.0, 0.0, 1.0])
    yaw = math.degrees(math.atan2(forward[1], forward[0]))
    pitch = math.degrees(math.atan2(forward[2], math.hypot(forward[0], forward[1])))
    right = rotation.T @ np.array([1.0, 0.0, 0.0])
    nominal_right = np.array([-math.sin(math.radians(yaw)), math.cos(math.radians(yaw)), 0.0])
    roll = math.degrees(math.asin(float(np.clip(np.dot(right, [0, 0, 1]), -1, 1))))
    if np.dot(right, nominal_right) < 0:
        roll = 180 - roll
    if roll > 90:
        roll -= 180
    elif roll < -90:
        roll += 180
    hfov = math.degrees(2 * math.atan(1920 / (2 * focal)))
    extrinsic["world_position"] = {
        "x": float(center[0] * 1000),
        "y": float(center[1] * 1000),
        "z": float(center[2] * 1000),
    }
    extrinsic["world_pose"] = {"roll": roll, "pitch": pitch, "yaw": yaw}
    extrinsic["effective_hfov_angle"] = hfov
    extrinsic["calibration_anchor"] = {
        "video_frame": args.anchor_video_frame,
        "tcam_t": args.anchor_tcam_t,
        "z_assumption": 0,
        "position_fixed": True,
        "correspondence_count": int(len(world_xy)),
        "median_reprojection_error_px": error,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    print(json.dumps({"world_pose": extrinsic["world_pose"], "effective_hfov_angle": hfov, "inliers": len(world_xy), "median_error_px": error}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
