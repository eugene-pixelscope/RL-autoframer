#!/usr/bin/env python3
"""Safely characterize a small camera-server PTZ step response.

The probe temporarily claims manual control, executes small pan/tilt steps around
the current pose, restores the original pose, and finally restores the previous
operation mode. It never changes camera-server configuration or controller gains.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path


def request_json(url: str, payload: dict | None = None) -> dict:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=3.0) as response:
        return json.load(response)


def camera_state(base_url: str, camera: str) -> dict:
    state = request_json(f"{base_url}/api/state-all")
    return state["camera_manager_state_all"]["name_to_camera_state_all"][camera]


def actual_ptzf(base_url: str, camera: str) -> dict:
    """Return controller-space PTZF; unbiased_ptzf_now is projection-space."""
    return camera_state(base_url, camera)["state"]["ptzf_now"]


def controller_tables(base_url: str, camera: str, vendor: str) -> dict:
    """Snapshot the active camera-server control law without changing it."""
    vendor_key = vendor.lower()
    if vendor_key == "bolin":
        paths = {
            "pan": "bolin-camera/pan-tilt-velocity-setter/pan-controller/config",
            "tilt": "bolin-camera/pan-tilt-velocity-setter/tilt-controller/config",
        }
    elif vendor_key == "mrmc":
        paths = {
            "pan": "mrmc-camera/ptzfi-setter/pan-setter/controller/config",
            "tilt": "mrmc-camera/ptzfi-setter/tilt-setter/controller/config",
        }
    else:
        return {}
    result = {}
    for axis, path in paths.items():
        response = request_json(
            f"{base_url}/api/cameras/{camera}/component/{path}")
        result[axis] = response.get("data", {})
    return result


def manual_target(base_url: str, camera: str, pan: float, tilt: float, zoom: float) -> None:
    request_json(
        f"{base_url}/api/cameras/{camera}/manual/control",
        {
            "target_position": None,
            "pan_mode": "VALUE",
            "pan_value": pan,
            "tilt_mode": "VALUE",
            "tilt_value": tilt,
            "zoom_mode": "VALUE",
            "hfov_angle": None,
            "hfov_radius": None,
            "zoom_value": zoom,
            "zoom_percent": None,
            "focus_mode": "NONE",
            "focus_value": None,
            "update_time": "",
        },
    )


def wait_and_sample(
    base_url: str,
    camera: str,
    target_pan: float,
    target_tilt: float,
    duration: float,
) -> list[dict[str, float]]:
    samples: list[dict[str, float]] = []
    start = time.monotonic()
    while time.monotonic() - start < duration:
        state = actual_ptzf(base_url, camera)
        samples.append(
            {
                "t": time.monotonic() - start,
                "pan": float(state["pan"]),
                "tilt": float(state["tilt"]),
                "target_pan": target_pan,
                "target_tilt": target_tilt,
            }
        )
    return samples


def wait_until_close(
    base_url: str,
    camera: str,
    target_pan: float,
    target_tilt: float,
    timeout: float = 4.0,
    tolerance: float = 0.08,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        actual = actual_ptzf(base_url, camera)
        if (
            abs(float(actual["pan"]) - target_pan) <= tolerance
            and abs(float(actual["tilt"]) - target_tilt) <= tolerance
        ):
            return


def step_metrics(samples: list[dict[str, float]], axis: str, initial: float, target: float) -> dict:
    delta = target - initial
    if not samples or abs(delta) < 1e-9:
        return {}
    times = [sample["t"] for sample in samples]
    values = [sample[axis] for sample in samples]
    progress = [(value - initial) / delta for value in values]

    def crossing(level: float) -> float | None:
        for timestamp, value in zip(times, progress):
            if value >= level:
                return timestamp
        return None

    velocities = [
        (values[index] - values[index - 1]) / (times[index] - times[index - 1])
        for index in range(1, len(values))
        if times[index] > times[index - 1]
    ]
    directional_velocity = [velocity * math.copysign(1.0, delta) for velocity in velocities]
    final_error = abs(values[-1] - target)
    peak_progress = max(progress)
    return {
        "samples": len(samples),
        "feedback_hz": (len(samples) - 1) / max(1e-9, times[-1] - times[0]),
        "onset_10_ms": None if crossing(0.10) is None else crossing(0.10) * 1000.0,
        "rise_10_90_ms": None
        if crossing(0.10) is None or crossing(0.90) is None
        else (crossing(0.90) - crossing(0.10)) * 1000.0,
        "peak_speed_deg_s": max(directional_velocity, default=0.0),
        "final_error_deg": final_error,
        "overshoot_deg": max(0.0, (peak_progress - 1.0) * abs(delta)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--camera", default="Main")
    parser.add_argument("--pan-step", type=float, default=1.0)
    parser.add_argument("--tilt-step", type=float, default=0.5)
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    parser.add_argument("--execute", action="store_true",
                        help="Actually move the camera; default is a dry-run plan")
    parser.add_argument("--output", type=Path,
                        help="Write the report/profile JSON atomically")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    control_config = request_json(
        f"{base_url}/api/cameras/{args.camera}/component/control-source-manager/config"
    )["data"]
    original_mode = control_config.get("operation_mode")
    original_camera_state = camera_state(base_url, args.camera)
    original = original_camera_state["state"]["ptzf_now"]
    vendor = str(original_camera_state.get("vendor", "unknown"))
    home_pan = float(original["pan"])
    home_tilt = float(original["tilt"])
    home_zoom = float(original["zoom"])
    report: dict = {
        "camera": args.camera,
        "vendor": vendor,
        "original_mode": original_mode,
        "home": {"pan": home_pan, "tilt": home_tilt, "zoom": home_zoom},
        "steps": [],
        "restored": False,
        "controller_tables": controller_tables(base_url, args.camera, vendor),
    }
    if not args.execute:
        report["dry_run"] = True
        report["planned_steps"] = {
            "pan_deg": [args.pan_step, -args.pan_step],
            "tilt_deg": [args.tilt_step, -args.tilt_step],
        }
        encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.output.with_suffix(args.output.suffix + ".tmp")
            temporary.write_text(encoded, encoding="utf-8")
            temporary.replace(args.output)
        print(encoded, end="")
        return

    try:
        request_json(
            f"{base_url}/api/cameras/{args.camera}/manual/start",
            {"manual_user": "px-bcamdetector-characterization"},
        )
        manual_target(base_url, args.camera, home_pan, home_tilt, home_zoom)
        wait_until_close(base_url, args.camera, home_pan, home_tilt)

        tests = [
            ("pan_positive", "pan", home_pan + args.pan_step, home_tilt),
            ("pan_negative", "pan", home_pan - args.pan_step, home_tilt),
            ("tilt_positive", "tilt", home_pan, home_tilt + args.tilt_step),
            ("tilt_negative", "tilt", home_pan, home_tilt - args.tilt_step),
        ]
        for name, axis, target_pan, target_tilt in tests:
            manual_target(base_url, args.camera, home_pan, home_tilt, home_zoom)
            wait_until_close(base_url, args.camera, home_pan, home_tilt)
            before = actual_ptzf(base_url, args.camera)
            initial = float(before[axis])
            target = target_pan if axis == "pan" else target_tilt
            manual_target(base_url, args.camera, target_pan, target_tilt, home_zoom)
            samples = wait_and_sample(
                base_url, args.camera, target_pan, target_tilt, args.hold_seconds
            )
            report["steps"].append(
                {"name": name, "axis": axis, "delta_deg": target - initial,
                 **step_metrics(samples, axis, initial, target)}
            )
    finally:
        try:
            manual_target(base_url, args.camera, home_pan, home_tilt, home_zoom)
            wait_until_close(base_url, args.camera, home_pan, home_tilt, timeout=5.0)
            request_json(f"{base_url}/api/cameras/{args.camera}/manual/stop", {})
            request_json(
                f"{base_url}/api/cameras/{args.camera}/set-operation-mode",
                {"operation_mode": original_mode},
            )
            final_state = camera_state(base_url, args.camera)
            final_actual = final_state["state"]["ptzf_now"]
            final_mode = final_state["control_source_manager_state"]["operation_mode"]
            report["restored"] = final_mode == original_mode
            report["final"] = {
                "pan": float(final_actual["pan"]),
                "tilt": float(final_actual["tilt"]),
                "zoom": float(final_actual["zoom"]),
                "operation_mode": final_mode,
            }
        finally:
            by_name = {step["name"]: step for step in report["steps"]}
            pan_p, pan_n = by_name.get("pan_positive", {}), by_name.get("pan_negative", {})
            tilt_p, tilt_n = by_name.get("tilt_positive", {}), by_name.get("tilt_negative", {})
            def seconds(step: dict, key: str, fallback: float) -> float:
                value = step.get(key)
                return fallback if value is None else float(value) / 1000.0
            def acceleration(step: dict, fallback: float) -> float:
                speed = float(step.get("peak_speed_deg_s", 0) or 0)
                rise = seconds(step, "rise_10_90_ms", 0)
                return fallback if rise <= 0 else max(fallback, 2 * speed / rise)
            rates = [float(step.get("feedback_hz", 0)) for step in report["steps"]]
            report["camera_profile"] = {
                "camera_id": args.camera,
                "dynamics": {
                    "pan_latency_s": max(seconds(pan_p,"onset_10_ms",.15),
                                         seconds(pan_n,"onset_10_ms",.15)),
                    "pan_speed_positive_dps": float(pan_p.get("peak_speed_deg_s",15)),
                    "pan_speed_negative_dps": float(pan_n.get("peak_speed_deg_s",15)),
                    "pan_acceleration_dps2": max(acceleration(pan_p,5),acceleration(pan_n,5)),
                    "tilt_latency_s": max(seconds(tilt_p,"onset_10_ms",.18),
                                          seconds(tilt_n,"onset_10_ms",.18)),
                    "tilt_speed_positive_dps": float(tilt_p.get("peak_speed_deg_s",10)),
                    "tilt_speed_negative_dps": float(tilt_n.get("peak_speed_deg_s",10)),
                    "tilt_acceleration_dps2": max(acceleration(tilt_p,4),acceleration(tilt_n,4)),
                    "zoom_latency_s": .20,
                    "zoom_in_coverage_mps": 5.0,
                    "zoom_out_coverage_mps": 10.0,
                    # HTTP observation cadence is not the native feedback delay.
                    # Keep a conservative placeholder until PtzEmitter/native
                    # velocity capture is available at the installation.
                    "feedback_delay_s": .04,
                    "video_delay_s": .10,
                    "control_rate_hz": sum(rates)/max(len(rates),1),
                },
                "unmeasured": [
                    "native feedback delay",
                    "zoom response",
                    "video pipeline delay",
                ],
            }
            encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                temporary = args.output.with_suffix(args.output.suffix + ".tmp")
                temporary.write_text(encoded, encoding="utf-8")
                temporary.replace(args.output)
            print(encoded, end="")


if __name__ == "__main__":
    main()
