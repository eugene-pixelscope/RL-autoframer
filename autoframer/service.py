#!/usr/bin/env python3
"""Replace the legacy autoframer with ball correction + learned framing.

The service consumes t-cam ``ball``/``person`` messages and the selected
b-cam detection stream, evaluates both TorchScript models at a fixed policy
rate, and publishes camera-server compatible target/coverage messages.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pika

ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ball_correction import BallInterpolator
from rl import (
    BcamBallObservation,
    CameraCalibration,
    CameraState,
    FramingPolicyRuntime,
    PersonObservation,
    PolicyInput,
    load_camera_dynamics,
)


@dataclass(frozen=True)
class MqSettings:
    host: str
    port: int
    vhost: str
    user: str
    password: str
    heartbeat: int

    def parameters(self) -> pika.ConnectionParameters:
        return pika.ConnectionParameters(
            host=self.host, port=self.port, virtual_host=self.vhost,
            credentials=pika.PlainCredentials(self.user, self.password),
            heartbeat=self.heartbeat,
        )


def load_calibration(path: Path, camera_name: str, profile_path: Path | None
                     ) -> tuple[CameraCalibration, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    manager = data.get("camera_manager_config_all", {}).get(
        "name_to_camera_config_all", {})
    camera = manager.get(camera_name, data)
    extrinsic = camera.get("camera_common_config_all", {}).get(
        "extrinsic_config_all", {}).get("config", camera.get("extrinsic", camera))
    position = extrinsic.get("world_position")
    if not isinstance(position, dict):
        raise ValueError(f"camera {camera_name!r}: world_position not found in {path}")
    field_positions = data.get("known_position_set_config", {}).get(
        "name_to_position", {})
    soccer = [value for key, value in field_positions.items() if key.startswith("Soccer")]
    if soccer:
        bounds = np.asarray([
            min(float(value["x"]) for value in soccer) / 1000,
            max(float(value["x"]) for value in soccer) / 1000,
            min(float(value["y"]) for value in soccer) / 1000,
            max(float(value["y"]) for value in soccer) / 1000,
        ], np.float32)
    else:
        bounds = np.asarray([-52.5, 52.5, -34.0, 34.0], np.float32)
    calibration = CameraCalibration(
        camera_name=camera_name,
        world_position_m=np.asarray([
            float(position["x"]), float(position["y"]), float(position["z"])
        ], np.float32) / 1000,
        dynamics=load_camera_dynamics(profile_path),
    )
    return calibration, bounds


class SharedObservations:
    def __init__(self, interpolator: BallInterpolator, camera_name: str):
        self.interpolator = interpolator
        self.camera_name = camera_name
        self.lock = threading.Lock()
        self.persons: tuple[PersonObservation, ...] = ()
        self.person_previous: dict[str, tuple[float, np.ndarray]] = {}
        self.bcam: BcamBallObservation | None = None
        self.counts = {"ball": 0, "person": 0, "bcam": 0}

    def ingest_tcam(self, routing_key: str, body: bytes) -> None:
        try:
            message = json.loads(body)
            received = time.monotonic()
            with self.lock:
                if routing_key == "ball":
                    if self.interpolator.ingest_ball_message(message, received):
                        self.counts["ball"] += 1
                elif routing_key == "person":
                    self.interpolator.ingest_person_message(message, received)
                    observations = []
                    current: dict[str, tuple[float, np.ndarray]] = {}
                    for item in message.get("person", []):
                        root = item.get("pose", {}).get("root", [])
                        entity_id = str(item.get("entity_id", ""))
                        if not entity_id or len(root) < 2:
                            continue
                        position = np.asarray((list(root) + [0, 0, 0])[:3], np.float32) / 1000
                        velocity = np.zeros(3, np.float32)
                        previous = self.person_previous.get(entity_id)
                        if previous and received > previous[0]:
                            velocity = np.clip(
                                (position - previous[1]) / (received - previous[0]), -12, 12)
                        confidence = float(item.get("status", {}).get("confidence") or 1)
                        observations.append(PersonObservation(
                            entity_id, received, position, velocity, confidence))
                        current[entity_id] = (received, position)
                    self.person_previous = current
                    self.persons = tuple(observations)
                    self.counts["person"] += 1
        except Exception as error:
            print(f"[warn] invalid t-cam {routing_key}: {error}", flush=True)

    def ingest_bcam(self, body: bytes) -> None:
        try:
            message = json.loads(body)
            if message.get("camera_name") != self.camera_name:
                return
            width = float(message.get("image_size", {}).get("width", 0))
            height = float(message.get("image_size", {}).get("height", 0))
            candidates = [item for item in message.get("object", [])
                          if item.get("role") == "ball"]
            best = max(candidates, key=lambda item: float(
                item.get("status", {}).get("confidence") or 0), default=None)
            received = time.monotonic()
            observation = None
            if best is not None and width > 0 and height > 0:
                x, y, w, h = (float(value) for value in best["bbox"]["xywh_px"])
                observation = BcamBallObservation(
                    self.camera_name, received,
                    np.asarray([x / width, y / height], np.float32),
                    np.asarray([w / width, h / height], np.float32),
                    float(best.get("status", {}).get("confidence") or 0), True)
            with self.lock:
                self.bcam = observation
                self.counts["bcam"] += 1
        except Exception as error:
            print(f"[warn] invalid b-cam message: {error}", flush=True)


class MqConsumer(threading.Thread):
    def __init__(self, settings: MqSettings, tcam_exchange: str,
                 bcam_exchange: str, camera_name: str,
                 observations: SharedObservations):
        super().__init__(name="autoframer-mq-consumer", daemon=True)
        self.settings = settings
        self.tcam_exchange = tcam_exchange
        self.bcam_exchange = bcam_exchange
        self.camera_name = camera_name
        self.observations = observations
        self.connection: pika.BlockingConnection | None = None
        self.stopping = threading.Event()

    def run(self) -> None:
        while not self.stopping.is_set():
            try:
                self.connection = pika.BlockingConnection(self.settings.parameters())
                channel = self.connection.channel()
                for exchange in (self.tcam_exchange, self.bcam_exchange):
                    channel.exchange_declare(
                        exchange=exchange, exchange_type="topic", durable=True)
                queue = channel.queue_declare(queue="", exclusive=True, auto_delete=True).method.queue
                channel.queue_bind(queue, self.tcam_exchange, routing_key="ball")
                channel.queue_bind(queue, self.tcam_exchange, routing_key="person")
                channel.queue_bind(queue, self.bcam_exchange, routing_key=self.camera_name)

                def callback(_channel: Any, method: Any, _props: Any, body: bytes) -> None:
                    if method.exchange == self.bcam_exchange:
                        self.observations.ingest_bcam(body)
                    else:
                        self.observations.ingest_tcam(method.routing_key, body)

                channel.basic_consume(queue, callback, auto_ack=True)
                channel.start_consuming()
            except Exception as error:
                if self.stopping.is_set():
                    return
                print(f"[mq] consumer reconnect after error: {error}", flush=True)
                time.sleep(1)

    def stop(self) -> None:
        self.stopping.set()
        if self.connection and self.connection.is_open:
            self.connection.add_callback_threadsafe(self.connection.close)


class CameraStateReader(threading.Thread):
    def __init__(self, base_url: str | None, camera_name: str,
                 initial: CameraState):
        super().__init__(name="camera-state-reader", daemon=True)
        self.base_url = base_url.rstrip("/") if base_url else None
        self.camera_name = camera_name
        self.lock = threading.Lock()
        self.value = initial
        self.running = True
        self.ready = threading.Event()

    def run(self) -> None:
        if not self.base_url:
            return
        previous_t = time.monotonic()
        previous = self.value
        while self.running:
            started = time.monotonic()
            try:
                with urllib.request.urlopen(
                    f"{self.base_url}/api/state-all", timeout=2.0) as response:
                    state = json.load(response)
                snapshots = state.get("data_store_client_state_all", {}).get(
                    "state", {}).get("last_snapshots", [])
                snapshot = next((item for item in snapshots
                                 if item.get("server_name") == self.camera_name), None)
                if snapshot:
                    now = time.monotonic()
                    target = np.asarray([
                        float(snapshot["pitch_coordinate_x"]) / 1000,
                        float(snapshot["pitch_coordinate_y"]) / 1000, 0,
                    ], np.float32)
                    coverage = max(1.0, 2 * float(snapshot["hfov_radius"]) / 1000)
                    dt = max(now - previous_t, 1e-3)
                    value = CameraState(
                        target, coverage,
                        (target[:2] - previous.target_m[:2]) / dt,
                        (coverage - previous.coverage_m) / dt)
                    with self.lock:
                        self.value = value
                    self.ready.set()
                    previous, previous_t = value, now
            except Exception as error:
                print(f"[camera-state] {error}", flush=True)
            time.sleep(max(0.0, .1 - (time.monotonic() - started)))

    def get(self) -> CameraState:
        with self.lock:
            return self.value


def baseline(ball: Any, persons: tuple[PersonObservation, ...],
             bounds: np.ndarray) -> tuple[np.ndarray, float]:
    target = ball.position_m.copy()
    target[:2] += ball.velocity_mps[:2] * (.38 + .22 * min(
        float(np.linalg.norm(ball.velocity_mps[:2])) / 12, 1))
    if persons:
        positions = np.stack([person.position_m[:2] for person in persons])
        distances = np.linalg.norm(positions - ball.position_m[:2], axis=1)
        weights = np.exp(-distances / 20)
        center = (positions * weights[:, None]).sum(0) / max(weights.sum(), 1e-6)
        pull = center - ball.position_m[:2]
        norm = np.linalg.norm(pull)
        if norm > 1e-6:
            target[:2] += pull * min(8 / norm, 1) * .45
    target[0] = np.clip(target[0], bounds[0] - 3, bounds[1] + 3)
    target[1] = np.clip(target[1], bounds[2] - 3, bounds[3] + 3)
    sigma = math.sqrt(max(float(np.linalg.eigvalsh(ball.covariance_m2).max()), 0))
    speed = float(np.linalg.norm(ball.velocity_mps[:2]))
    coverage = float(np.clip(
        40 + .5 * speed + 10 * min(ball.age_s, 2) + 1.5 * sigma
        + 8 * (1 - ball.confidence), 30, 72))
    return target, coverage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--policy-model", type=Path, required=True)
    parser.add_argument("--ball-model", type=Path, required=True)
    parser.add_argument("--camera-profile", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--camera-server", help="Optional camera-server base URL")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5672)
    parser.add_argument("--vhost", default="/")
    parser.add_argument("--user", default="guest")
    parser.add_argument("--password", default=os.environ.get("MQ_PASSWORD", "guest"))
    parser.add_argument("--heartbeat", type=int, default=60)
    parser.add_argument("--tcam-exchange", default="_pxrecon.reconstructed")
    parser.add_argument("--bcam-exchange", default="_pxbcam.detect")
    parser.add_argument("--output-exchange", required=True)
    parser.add_argument("--output-routing-key",
                        help="Defaults to --camera")
    parser.add_argument("--policy-hz", type=float, default=30.0)
    parser.add_argument("--dry-run", action="store_true",
                        help="Run inference and logs without publishing")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for path in (args.policy_model, args.ball_model, args.calibration):
        if not path.is_file():
            raise SystemExit(f"missing file: {path}")
    if args.camera_profile and not args.camera_profile.is_file():
        raise SystemExit(f"missing file: {args.camera_profile}")
    if args.policy_hz <= 0:
        raise SystemExit("--policy-hz must be positive")

    calibration, bounds = load_calibration(
        args.calibration, args.camera, args.camera_profile)
    interpolator = BallInterpolator(args.ball_model)
    policy = FramingPolicyRuntime(args.policy_model)
    observations = SharedObservations(interpolator, args.camera)
    settings = MqSettings(args.host, args.port, args.vhost, args.user,
                          args.password, args.heartbeat)
    consumer = MqConsumer(settings, args.tcam_exchange, args.bcam_exchange,
                          args.camera, observations)
    initial = CameraState(np.zeros(3, np.float32), 52.0)
    camera_reader = CameraStateReader(args.camera_server, args.camera, initial)
    previous = initial
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    publisher_connection = None
    publisher_channel = None
    if not args.dry_run:
        publisher_connection = pika.BlockingConnection(settings.parameters())
        publisher_channel = publisher_connection.channel()
        publisher_channel.exchange_declare(
            exchange=args.output_exchange, exchange_type="topic", durable=True)
    consumer.start(); camera_reader.start()
    if args.camera_server and not camera_reader.ready.wait(timeout=5.0):
        consumer.stop(); camera_reader.running = False
        raise SystemExit(
            f"camera-server did not provide data-store state for {args.camera!r}")
    print(f"[service] camera={args.camera} policy={args.policy_model} "
          f"profile={args.camera_profile or 'defaults'} dry_run={args.dry_run}", flush=True)
    print(f"[mq] {args.tcam_exchange}/ball,person + "
          f"{args.bcam_exchange}/{args.camera} -> "
          f"{args.output_exchange}/{args.output_routing_key or args.camera}", flush=True)
    next_tick = time.monotonic()
    published = 0
    try:
        while not stop.is_set():
            next_tick += 1 / args.policy_hz
            now = time.monotonic()
            with observations.lock:
                belief = interpolator.predict(now)
                persons = observations.persons
                bcam = observations.bcam
                counts = dict(observations.counts)
            if belief is not None:
                base_target, base_coverage = baseline(belief, persons, bounds)
                actual = camera_reader.get()
                if args.camera_server is None:
                    actual = previous
                command = policy.step(PolicyInput(
                    evaluated_at_s=now, ball=belief, persons=persons,
                    bcam_ball=bcam, calibration=calibration,
                    actual_camera=actual, previous_command=previous,
                    baseline_target_m=base_target,
                    baseline_coverage_m=base_coverage))
                previous = CameraState(command.target_m, command.coverage_m)
                message = command.to_autoframer_camera_message(time.time())
                if publisher_channel is not None:
                    publisher_channel.basic_publish(
                        exchange=args.output_exchange,
                        routing_key=args.output_routing_key or args.camera,
                        body=json.dumps(message, separators=(",", ":")),
                        properties=pika.BasicProperties(content_type="application/json"))
                published += 1
                if published % max(1, int(args.policy_hz * 5)) == 0:
                    print(f"[policy] n={published} target={command.target_m[:2]} "
                          f"coverage={command.coverage_m:.1f} inputs={counts}", flush=True)
            time.sleep(max(0.0, next_tick - time.monotonic()))
    finally:
        camera_reader.running = False
        consumer.stop()
        if publisher_connection and publisher_connection.is_open:
            publisher_connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
