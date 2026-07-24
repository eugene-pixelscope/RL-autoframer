#!/usr/bin/env python3
"""Run a framing policy sequentially and save seekable rule/RL trajectories."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl.runtime.policy_model import HIDDEN_SIZE


def load_training_module():
    path = Path(__file__).parents[1] / "rl" / "training" / "framing_environment.py"
    spec = importlib.util.spec_from_file_location("framing_train", path)
    value = importlib.util.module_from_spec(spec); assert spec.loader; spec.loader.exec_module(value)
    return value


def move_target(current, desired, maximum):
    delta = desired - current; distance = np.linalg.norm(delta)
    return current + delta * min(1.0, maximum / max(distance, 1e-6))


def advance_target(current, velocity, desired, dt):
    desired_velocity=(desired-current)*1.2;speed=np.linalg.norm(desired_velocity)
    if speed>8:desired_velocity*=8/speed
    delta=desired_velocity-velocity;length=np.linalg.norm(delta)
    if length>6*dt:delta*=6*dt/length
    velocity=velocity+delta
    return current+velocity*dt,velocity


def advance_hfov(current, velocity, desired, dt):
    error=desired-current;desired_velocity=np.clip(error*.8,-1.5,1.5) if abs(error)>=2 else 0
    velocity+=np.clip(desired_velocity-velocity,-2*dt,2*dt)
    return current+velocity*dt,velocity


def angle_error(camera, target, ball):
    a = np.arctan2(ball[1]-camera[1], ball[0]-camera[0])
    b = np.arctan2(target[1]-camera[1], target[0]-camera[0])
    return np.arctan2(np.sin(a-b), np.cos(a-b))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--field-config", type=Path, required=True)
    parser.add_argument("--bcam", type=Path, required=True)
    parser.add_argument("--sync", type=Path, required=True)
    parser.add_argument("--physics-ball-model", type=Path)
    parser.add_argument("--include-test-camera", action="store_true")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policy-name", required=True,
                        help="Stable simulator selector id, e.g. recurrent_best")
    parser.add_argument("--target-action-scale", type=float, default=10.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int,
                        help="Optional short-range smoke/preview generation")
    args = parser.parse_args(); training = load_training_module()
    replay = training.build_replay(args.index, args.field_config, args.bcam, args.sync,
                                   args.physics_ball_model,
                                   include_test_camera=args.include_test_camera)
    policy = torch.jit.load(str(args.model), map_location="cpu").eval(); torch.set_num_threads(1)
    fps=float(replay["fps"]); count=len(replay["ball_xy"])
    if args.max_frames is not None:count=min(count,max(args.max_frames,3))
    camera_count=len(replay["camera_names"])
    env=training.VectorReplayEnv(replay,camera_count,torch.device("cpu"),episode=count,
                                 target_action_scale=args.target_action_scale)
    env.index[:]=0;env.steps[:]=0;env.camera_xyz[:]=torch.from_numpy(replay["camera_xyz"])
    env.camera_type[:]=torch.arange(camera_count);motor=torch.tensor([[6.5,4.5,4.,6.],[8.5,6.5,6.,10.],[8.,6.,5.5,9.],[8.,6.,5.5,9.]])[:camera_count]
    env.target_speed_limit[:]=motor[:,0];env.target_accel_limit[:]=motor[:,1];env.zoom_speed_limit[:]=motor[:,2];env.zoom_accel_limit[:]=motor[:,3]
    env.target_jerk_limit[:]=env.target_accel_limit*6;env.zoom_jerk_limit[:]=env.zoom_accel_limit*6
    env.latency_steps[:]=torch.tensor([3,2,2,2])[:camera_count];env.lens_scale[:]=1;env.lens_bias[:]=0;env.action_history[:]=0
    env.target[:]=torch.from_numpy(np.repeat(replay["belief_xy"][:1],camera_count,axis=0));env.command_target[:]=env.target;env.coverage[:]=52;env.command_coverage[:]=52
    env.previous_action[:]=0;env.target_velocity[:]=0;env.target_acceleration[:]=0
    env.coverage_velocity[:]=0;env.coverage_acceleration[:]=0;env.pan_velocity[:]=0
    env.pan_reversal_score[:]=0;env.zoom_reversal_score[:]=0
    env.minimum_safe_coverage[:]=30;env.safety_coverage_floor[:]=30
    env.safety_risk[:]=0;env.safety_hold_remaining[:]=0
    env.sync_offset[:]=torch.linspace(-.08,.08,camera_count);env.sync_drift[:]=torch.linspace(-2/2496,2/2496,camera_count);env.sync_jitter[:]=0
    shape=(camera_count,count)
    rule_target=np.zeros((*shape,2),np.float32);rule_hfov=np.zeros(shape,np.float32);rule_coverage=np.zeros(shape,np.float32)
    rl_target=np.zeros((*shape,2),np.float32);rl_hfov=np.zeros(shape,np.float32);rl_coverage=np.zeros(shape,np.float32);rl_action=np.zeros((*shape,3),np.float32)
    rl_visible=np.zeros(shape,np.float32);bcam_detected=np.zeros(shape,np.float32);bcam_confidence=np.zeros(shape,np.float32)
    command_target=np.zeros((*shape,2),np.float32);command_coverage=np.zeros(shape,np.float32);outside_fraction=np.zeros(shape,np.float32)
    hidden=torch.zeros(camera_count,HIDDEN_SIZE)
    for index in range(count-2):
        with torch.inference_mode(): action,hidden=policy(*env.structured_observation(),hidden)
        base_target,base_coverage=env.baseline();rule_target[:,index]=base_target.numpy();rule_coverage[:,index]=base_coverage.numpy()
        base_xyz=torch.cat((base_target,torch.zeros(camera_count,1)),1);base_distance=torch.linalg.vector_norm(base_xyz-env.camera_xyz,dim=1);rule_hfov[:,index]=torch.rad2deg(2*torch.atan2(base_coverage/2,base_distance)).numpy()
        _,_,done,info=env.step(action);hidden=hidden*((~done).float()[:,None])
        rl_target[:,index]=env.target.numpy();rl_coverage[:,index]=env.coverage.numpy();rl_hfov[:,index]=info["hfov_angle"].numpy();rl_action[:,index]=action.numpy()
        rl_visible[:,index]=info["visible"].numpy();bcam_detected[:,index]=info["bcam_detected"].numpy();bcam_confidence[:,index]=info["bcam_confidence"].numpy()
        command_target[:,index]=info["command_target"].numpy();command_coverage[:,index]=info["command_coverage"].numpy();outside_fraction[:,index]=info["outside_fraction"].numpy()
        if (index+1)%1000==0:
            print(f"trajectory {index+1}/{count} frames",flush=True)
    for value in (rule_target,rule_hfov,rule_coverage,rl_target,rl_hfov,rl_coverage,rl_action,rl_visible,bcam_detected,bcam_confidence,command_target,command_coverage,outside_fraction):
        value[:,-2:]=value[:,-3:-2]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,policy_name=np.asarray(args.policy_name),camera_names=np.asarray(replay["camera_names"]),rule_target=rule_target,rule_hfov=rule_hfov,rule_coverage=rule_coverage,
                        rl_target=rl_target,rl_hfov=rl_hfov,rl_coverage=rl_coverage,rl_action=rl_action,
                        rl_visible=rl_visible,bcam_detected=bcam_detected,
                        bcam_confidence=bcam_confidence,command_target=command_target,
                        command_coverage=command_coverage,outside_fraction=outside_fraction,
                        fps=np.float32(fps))
    print(f"saved {count} frames to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
