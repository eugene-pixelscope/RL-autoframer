#!/usr/bin/env python3
"""Replay t-cam immediately and start b-cam after a configured delay."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import pika


DEFAULT_FPS_NUM = 60000
DEFAULT_FPS_DEN = 1001
DEFAULT_TCAM_FPS = 30.0


@dataclass(frozen=True)
class MqConfig:
    host: str
    port: int
    vhost: str
    user: str
    password: str
    heartbeat: int


def connect_mq(config: MqConfig, exchange: str) -> tuple[pika.BlockingConnection, Any]:
    connection = pika.BlockingConnection(
        pika.ConnectionParameters(
            host=config.host,
            port=config.port,
            virtual_host=config.vhost,
            credentials=pika.PlainCredentials(config.user, config.password),
            heartbeat=config.heartbeat,
        )
    )
    channel = connection.channel()
    channel.exchange_declare(exchange=exchange, exchange_type="topic", durable=True)
    return connection, channel


def wait_until(connection: pika.BlockingConnection, deadline: float, stop: mp.synchronize.Event) -> bool:
    while not stop.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            connection.process_data_events(time_limit=0)
            return True
        connection.sleep(min(remaining, 0.25))
    return False


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                item = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                print(f"[warn] {path.name}:{line_no}: invalid JSON; skipped", file=sys.stderr)
                continue
            if isinstance(item, dict):
                yield item


def bcam_worker(
    config: MqConfig,
    exchange: str,
    source: str,
    fps_num: int,
    fps_den: int,
    shared_start: float,
    delay_sec: float,
    speed: float,
    duration: float | None,
    loop: bool,
    loop_clock: Any,
    loop_barrier: Any,
    stop: mp.synchronize.Event,
) -> None:
    connection, channel = connect_mq(config, exchange)
    fps = fps_num / fps_den
    published = 0
    try:
        while not stop.is_set():
            first_frame: int | None = None
            for message in iter_jsonl(Path(source)):
                frame_no = message.get("frame_no")
                if not isinstance(frame_no, int):
                    continue
                if first_frame is None:
                    first_frame = frame_no
                source_sec = (frame_no - first_frame) / fps
                timeline_sec = delay_sec + source_sec
                if duration is not None and timeline_sec > duration:
                    break
                deadline = shared_start + timeline_sec / speed
                if not wait_until(connection, deadline, stop):
                    break
                if not isinstance(message.get("object"), list) or not isinstance(message.get("person"), list):
                    print(f"[warn] b-cam frame {frame_no}: invalid MQ payload; skipped", file=sys.stderr)
                    continue
                message_routing_key = message.get("camera_name")
                if not isinstance(message_routing_key, str) or not message_routing_key:
                    print(f"[warn] b-cam frame {frame_no}: missing camera_name; skipped", file=sys.stderr)
                    continue
                channel.basic_publish(
                    exchange=exchange,
                    routing_key=message_routing_key,
                    body=json.dumps(message, ensure_ascii=False, separators=(",", ":")),
                    properties=pika.BasicProperties(content_type="application/json"),
                )
                published += 1
                if published % 5000 == 0:
                    print(f"[bcam] published {published:,} (frame {frame_no})", flush=True)
            if not loop or stop.is_set():
                break
            shared_start = synchronize_next_loop(loop_clock, loop_barrier, stop)
            if shared_start is None:
                break
        print(f"[bcam] done: {published:,} messages", flush=True)
    finally:
        if connection.is_open:
            connection.close()


def tcam_worker(
    config: MqConfig,
    exchange: str,
    source: str,
    shared_start: float,
    speed: float,
    duration: float | None,
    kinds: frozenset[str],
    loop: bool,
    loop_clock: Any,
    loop_barrier: Any,
    stop: mp.synchronize.Event,
) -> None:
    connection, channel = connect_mq(config, exchange)
    published = 0
    try:
        while not stop.is_set():
            first_t: float | None = None
            for envelope in iter_jsonl(Path(source)):
                timestamp, routing_key, payload = envelope.get("t"), envelope.get("rk"), envelope.get("m")
                if not isinstance(timestamp, (int, float)):
                    continue
                if first_t is None:
                    first_t = float(timestamp)
                source_sec = float(timestamp) - first_t
                if duration is not None and source_sec > duration:
                    break
                if routing_key not in kinds or payload is None:
                    continue
                deadline = shared_start + source_sec / speed
                if not wait_until(connection, deadline, stop):
                    break
                channel.basic_publish(
                    exchange=exchange,
                    routing_key=routing_key,
                    body=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                    properties=pika.BasicProperties(content_type="application/json"),
                )
                published += 1
                if published % 5000 == 0:
                    print(f"[tcam] published {published:,} (t={timestamp:.3f})", flush=True)
            if not loop or stop.is_set():
                break
            shared_start = synchronize_next_loop(loop_clock, loop_barrier, stop)
            if shared_start is None:
                break
        print(f"[tcam] done: {published:,} messages", flush=True)
    finally:
        if connection.is_open:
            connection.close()


def synchronize_next_loop(loop_clock: Any, barrier: Any, stop: mp.synchronize.Event) -> float | None:
    """Keep both publishers on the same clock when restarting a loop."""
    try:
        elected = barrier.wait(timeout=10)
        if elected == 0:
            loop_clock.value = time.monotonic() + 1.0
        barrier.wait(timeout=10)
        return float(loop_clock.value)
    except Exception:
        stop.set()
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bcam", type=Path, default=Path("output/full-conf010-iou010/detections.jsonl"))
    parser.add_argument("--tcam", type=Path, default=Path("/home/kwon/Downloads/0719/replay0719.jsonl"))
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5672)
    parser.add_argument("--vhost", default="/")
    parser.add_argument("--user", default="guest")
    parser.add_argument("--password", default=os.environ.get("MQ_PASSWORD", "guest"))
    parser.add_argument("--heartbeat", type=int, default=60)
    parser.add_argument("--bcam-exchange", default="_pxbcam.detect")
    parser.add_argument("--tcam-exchange", default="_pxrecon.reconstructed")
    parser.add_argument("--tcam-kinds", choices=("ball", "person", "both"), default="both")
    parser.add_argument("--speed", type=float, default=1.0)
    delay = parser.add_mutually_exclusive_group()
    delay.add_argument(
        "--bcam-delay-sec",
        type=float,
        default=0.0,
        help="source-time seconds to wait after t-cam starts before publishing b-cam",
    )
    delay.add_argument(
        "--bcam-delay-frames",
        type=float,
        help="t-cam frames to wait before publishing b-cam",
    )
    parser.add_argument("--tcam-fps", type=float, default=DEFAULT_TCAM_FPS)
    parser.add_argument("--duration", type=float, help="source-time seconds to publish")
    parser.add_argument("--startup-delay", type=float, default=2.0)
    parser.add_argument("--loop", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if (
        args.speed <= 0
        or args.bcam_delay_sec < 0
        or (args.bcam_delay_frames is not None and args.bcam_delay_frames < 0)
        or args.tcam_fps <= 0
        or (args.duration is not None and args.duration <= 0)
    ):
        raise SystemExit(
            "--speed and --tcam-fps must be > 0; b-cam delay must be >= 0; "
            "--duration must be > 0 when provided"
        )
    if args.loop and args.duration is None:
        raise SystemExit("--loop requires --duration so both source processes end each pass together")
    for source in (args.bcam, args.tcam):
        if not source.is_file():
            raise SystemExit(f"missing input: {source}")
    fps_num, fps_den = DEFAULT_FPS_NUM, DEFAULT_FPS_DEN
    bcam_delay_sec = (
        args.bcam_delay_frames / args.tcam_fps
        if args.bcam_delay_frames is not None
        else args.bcam_delay_sec
    )
    kinds = frozenset(("ball", "person") if args.tcam_kinds == "both" else (args.tcam_kinds,))
    mq = MqConfig(args.host, args.port, args.vhost, args.user, args.password, args.heartbeat)
    context = mp.get_context("spawn")
    stop = context.Event()
    shared_start = time.monotonic() + args.startup_delay
    loop_clock = context.Value("d", shared_start)
    loop_barrier = context.Barrier(2)

    common = (mq,)
    bcam = context.Process(
        name="bcam-replay",
        target=bcam_worker,
        args=common + (
            args.bcam_exchange, str(args.bcam), fps_num, fps_den,
            shared_start, bcam_delay_sec, args.speed, args.duration, args.loop,
            loop_clock, loop_barrier, stop,
        ),
    )
    tcam = context.Process(
        name="tcam-replay",
        target=tcam_worker,
        args=common + (
            args.tcam_exchange, str(args.tcam), shared_start, args.speed, args.duration,
            kinds, args.loop, loop_clock, loop_barrier, stop,
        ),
    )

    def request_stop(_signum: int, _frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    print(
        f"[sync] t-cam starts immediately; b-cam starts after {bcam_delay_sec:.6f}s "
        f"({bcam_delay_sec * args.tcam_fps:.3f} t-cam frames); speed={args.speed}x",
        flush=True,
    )
    print(f"[mq] bcam -> {args.bcam_exchange}/<camera_name>", flush=True)
    print(f"[mq] tcam -> {args.tcam_exchange}/{','.join(sorted(kinds))}", flush=True)
    bcam.start()
    tcam.start()
    try:
        while bcam.is_alive() or tcam.is_alive():
            bcam.join(timeout=0.5)
            tcam.join(timeout=0.5)
            if (bcam.exitcode not in (None, 0)) or (tcam.exitcode not in (None, 0)):
                stop.set()
    finally:
        stop.set()
        bcam.join(timeout=5)
        tcam.join(timeout=5)
        for process in (bcam, tcam):
            if process.is_alive():
                process.terminate()
                process.join()
    return 0 if bcam.exitcode == 0 and tcam.exitcode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
