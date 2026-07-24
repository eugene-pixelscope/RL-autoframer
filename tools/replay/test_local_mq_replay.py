#!/usr/bin/env python3
"""Short integration test for synchronized replay against a local RabbitMQ."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pika


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5672)
    parser.add_argument("--user", default="user")
    parser.add_argument("--password", default=os.environ.get("MQ_PASSWORD", "password"))
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--bcam-delay-sec", type=float, default=0.1)
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()

    parameters = pika.ConnectionParameters(
        args.host,
        args.port,
        "/",
        pika.PlainCredentials(args.user, args.password),
        heartbeat=60,
    )
    connection = pika.BlockingConnection(parameters)
    channel = connection.channel()
    channel.exchange_declare("_pxbcam.detect", exchange_type="topic", durable=True)
    channel.exchange_declare("_pxrecon.reconstructed", exchange_type="topic", durable=True)
    bcam_queue = channel.queue_declare("", exclusive=True, auto_delete=True).method.queue
    tcam_queue = channel.queue_declare("", exclusive=True, auto_delete=True).method.queue
    channel.queue_bind(bcam_queue, "_pxbcam.detect", "Goalpost-R")
    channel.queue_bind(tcam_queue, "_pxrecon.reconstructed", "ball")
    channel.queue_bind(tcam_queue, "_pxrecon.reconstructed", "person")

    env = os.environ.copy()
    env["MQ_PASSWORD"] = args.password
    command = [
        sys.executable,
        "tools/replay/replay_bcam_tcam_mq.py",
        "--host", args.host,
        "--port", str(args.port),
        "--user", args.user,
        "--duration", str(args.duration),
        "--bcam-delay-sec", str(args.bcam_delay_sec),
        "--speed", str(args.speed),
        "--startup-delay", "0.5",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    received: dict[str, list[tuple[str, dict]]] = {"bcam": [], "tcam": []}
    first_received_at: dict[str, float] = {}
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        for name, queue in (("bcam", bcam_queue), ("tcam", tcam_queue)):
            method, _properties, body = channel.basic_get(queue, auto_ack=True)
            if method:
                first_received_at.setdefault(name, time.monotonic())
                received[name].append((method.routing_key, json.loads(body)))
        if process.poll() is not None:
            # Drain messages already queued by the publishers.
            empty = True
            for name, queue in (("bcam", bcam_queue), ("tcam", tcam_queue)):
                while True:
                    method, _properties, body = channel.basic_get(queue, auto_ack=True)
                    if not method:
                        break
                    empty = False
                    first_received_at.setdefault(name, time.monotonic())
                    received[name].append((method.routing_key, json.loads(body)))
            if empty:
                break
        connection.process_data_events(time_limit=0.01)
        time.sleep(0.005)

    output = process.communicate(timeout=5)[0]
    connection.close()
    if process.returncode:
        print(output, file=sys.stderr)
        raise SystemExit(f"replay exited with {process.returncode}")
    if not received["bcam"] or not received["tcam"]:
        raise SystemExit(f"missing messages: bcam={len(received['bcam'])}, tcam={len(received['tcam'])}")

    bcam_rk, bcam = received["bcam"][0]
    tcam_rk, tcam = received["tcam"][0]
    assert bcam_rk == bcam["camera_name"] == "Goalpost-R"
    assert bcam["frame_no"] == 0
    assert set(bcam) == {"camera_name", "frame_no", "image_size", "object", "person"}
    assert tcam_rk in {"ball", "person"}
    assert isinstance(tcam.get("object"), list) and isinstance(tcam.get("person"), list)

    expected_bcam = next(
        message
        for message in map(json.loads, Path("output/full-conf010-iou010/detections.jsonl").open())
        if message["frame_no"] == 0
    )
    expected_tcam_envelope = next(
        envelope
        for envelope in map(json.loads, Path("/home/kwon/Downloads/0719/replay0719.jsonl").open())
        if envelope.get("rk") in {"ball", "person"}
    )
    assert bcam == expected_bcam
    assert tcam_rk == expected_tcam_envelope["rk"]
    assert tcam == expected_tcam_envelope["m"]
    actual_delay = first_received_at["bcam"] - first_received_at["tcam"]
    expected_delay = args.bcam_delay_sec / args.speed
    assert actual_delay >= max(0.0, expected_delay - 0.04)
    print(output, end="")
    print(f"[test] bcam: {len(received['bcam'])} messages, first={bcam_rk}/frame {bcam['frame_no']}")
    print(f"[test] tcam: {len(received['tcam'])} messages, first={tcam_rk}")
    print(f"[test] first-message delay: {actual_delay:.3f}s (expected {expected_delay:.3f}s)")
    print("[test] routing keys and exact JSONL-to-MQ payload equality: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
