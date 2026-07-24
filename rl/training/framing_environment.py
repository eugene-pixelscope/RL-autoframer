#!/usr/bin/env python3
"""Vectorized replay environment shared by recurrent PPO and simulation tools.

The deployable policy and contracts live in :mod:`rl.runtime`; this module only
provides replay loading, observations, dynamics, and rewards for current
training and simulation.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).parents[2]


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); assert spec.loader; spec.loader.exec_module(value)
    return value


ball_tools = module("ball_tools", PROJECT_ROOT / "ball_correction" / "training" / "train_ball_gap_gru.py")
player_tools = module("player_tools", PROJECT_ROOT / "ball_correction" / "training" / "train_ball_player_gru.py")
simulator = module("tcam_sim", PROJECT_ROOT / "simulator" / "tcam_simulator.py")


def sanitize_person_snapshots(times, snapshots, bounds, hold_seconds=.35,
                              maximum_speed=12.0):
    """Remove implausible tracks and bridge brief per-entity message gaps."""
    min_x,max_x,min_y,max_y=(float(value) for value in bounds)
    state={};result=[]
    for timestamp,raw in zip(times,snapshots):
        current={}
        for entity_id,position in raw.items():
            if not (min_x-1<=position[0]<=max_x+1 and min_y-1<=position[1]<=max_y+1):
                continue
            if entity_id in state:
                previous,previous_t=state[entity_id]
                dt=max(float(timestamp)-previous_t,1e-6)
                if np.linalg.norm(position-previous)/dt>maximum_speed:
                    position=previous.copy()
            current[entity_id]=position
            state[entity_id]=(position,float(timestamp))
        for entity_id,(position,last_t) in list(state.items()):
            age=float(timestamp)-last_t
            if entity_id not in current and age<=hold_seconds:
                # Do not retain an old ID beside a likely replacement ID.
                duplicate=any(np.linalg.norm(position-value)<.75 for value in current.values())
                if not duplicate:
                    current[entity_id]=position
            elif age>hold_seconds:
                state.pop(entity_id,None)
        result.append(current)
    return result


def load_bcam(path: Path, timeline: np.ndarray, sync: Path) -> np.ndarray:
    mapping = json.loads(sync.read_text(encoding="utf-8"))["mapping"]
    offset = float(mapping["replay_t_offset_sec"])
    video_fps = 60000 / 1001
    rows = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            message = json.loads(line)
            objects = [item for item in message.get("object", []) if item.get("role") == "ball"]
            best = max(objects, key=lambda item: item.get("status", {}).get("confidence", 0), default=None)
            if best:
                cx, cy, width, height = best["bbox"]["xywh_px"]
                confidence = float(best.get("status", {}).get("confidence", 0))
                rows.append((message["frame_no"], confidence >= .5, cx / 1920 - .5, cy / 1080 - .5,
                             math.sqrt(width * height) / math.sqrt(1920 * 1080), confidence))
            else:
                rows.append((message["frame_no"], 0, 0, 0, 0, 0))
    data = np.asarray(rows, dtype=np.float32)
    frame = np.rint((timeline - offset) * video_fps).astype(np.int64)
    valid = (frame >= 0) & (frame < len(data))
    result = np.zeros((len(timeline), 6), np.float32)
    result[:, 0] = valid
    result[valid, 1:] = data[frame[valid], 1:]
    return result


def infer_ball_belief(points, source_index, ball_age, person_t, snapshots,
                      model_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the unified ball model at each replay sample.

    The returned covariance is ``sx, sy, rho, major_sigma`` in field metres.
    At an observed sample the horizon is zero, so the belief remains anchored to
    the measurement while retaining the model's uncertainty estimate.
    """
    unique = np.unique(source_index)
    sequences = np.stack([ball_tools.make_features(points, int(i)) for i in unique])
    contexts_all = player_tools.player_contexts(points, person_t, snapshots)
    contexts = np.stack([contexts_all[int(i)] for i in unique]).astype(np.float32)
    reverse = np.searchsorted(unique, source_index)
    sequence = sequences[reverse]
    players = contexts[reverse]
    horizon = np.clip(ball_age, 0, 2).astype(np.float32)[:, None]
    model = torch.jit.load(str(model_path), map_location="cpu").eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(sequence), 8192):
            stop = start + 8192
            outputs.append(model(torch.from_numpy(sequence[start:stop]),
                                 torch.from_numpy(horizon[start:stop]),
                                 torch.from_numpy(players[start:stop])).numpy())
    output = np.concatenate(outputs)
    anchor = np.stack([points[int(i)]["xy"] for i in source_index]).astype(np.float32)
    belief = anchor + output[:, :2]
    sx, sy, rho = output[:, 2], output[:, 3], output[:, 4]
    trace = sx*sx + sy*sy
    root = np.sqrt(np.maximum((sx*sx-sy*sy)**2 + 4*(rho*sx*sy)**2, 0))
    major = np.sqrt(np.maximum((trace + root) / 2, 1e-6))
    covariance = np.stack((sx, sy, rho, major), axis=1).astype(np.float32)
    return belief.astype(np.float32), covariance, output[:, 5:9].astype(np.float32)


def build_replay(index: Path, field_config: Path, bcam: Path, sync: Path,
                 physics_model: Path | None = None, fps: float = 30,
                 include_test_camera: bool = False) -> dict:
    connection = sqlite3.connect(index)
    metadata = {key: json.loads(value) for key, value in
                connection.execute("SELECT key,value FROM metadata")}
    connection.close()
    first_t, last_t = float(metadata["first_t"]), float(metadata["last_t"])
    timeline = first_t + np.arange(int((last_t - first_t) * fps) + 1) / fps
    points = ball_tools.load_points(index)
    ball_t = np.asarray([point["t"] for point in points])
    source_index = np.clip(np.searchsorted(ball_t, timeline, side="right") - 1, 0, len(points) - 1)
    ball_xy = np.stack([points[index]["xy"] for index in source_index]).astype(np.float32)
    ball_v = np.stack([points[index]["v"] for index in source_index]).astype(np.float32)
    ball_age = np.maximum(0, timeline - ball_t[source_index]).astype(np.float32)
    # A sample is observed only when a new t-cam message arrived in this 30 Hz
    # interval. Holding the last coordinate must not look like a fresh detection.
    ball_observed = (ball_age < (1 / fps + 1e-6)).astype(np.float32)
    ball_source_confidence = np.asarray([
        points[index].get("confidence", 1.0) for index in source_index
    ], dtype=np.float32) * ball_observed

    field, cameras = simulator.load_scene_config(field_config)
    field_bounds = np.asarray([
        field["min_x"], field["max_x"], field["min_y"], field["max_y"]
    ], np.float32) / 1000
    person_t, snapshots = player_tools.load_person_snapshots(index)
    snapshots = sanitize_person_snapshots(person_t, snapshots, field_bounds)
    person_index = np.clip(np.searchsorted(person_t, timeline, side="right") - 1, 0, len(person_t) - 1)
    summary = np.zeros((len(timeline), 4), np.float32)
    people_xy = np.zeros((len(timeline), 24, 2), np.float32)
    people_velocity = np.zeros((len(timeline), 24, 2), np.float32)
    people_mask = np.zeros((len(timeline), 24), np.float32)
    cached = {}
    for row, index in enumerate(person_index):
        index = int(index)
        if index not in cached:
            positions = np.stack(list(snapshots[index].values())) if snapshots[index] else np.zeros((1, 2))
            cached[index] = np.r_[positions.mean(0), positions.std(0)].astype(np.float32)
        summary[row] = cached[index]
        if snapshots[index]:
            entities=list(snapshots[index].items())
            entities.sort(key=lambda item:np.linalg.norm(item[1]-ball_xy[row]))
            previous=snapshots[index-1] if index else {}
            dt=float(person_t[index]-person_t[index-1]) if index else 0
            for column,(entity_id,position) in enumerate(entities[:24]):
                people_xy[row,column]=position
                if dt>1e-3 and entity_id in previous:
                    people_velocity[row,column]=np.clip(
                        (position-previous[entity_id])/dt,-12,12)
                people_mask[row,column]=1
    requested = ["Goalpost-R", "Replay-L", "Replay-R"]
    if include_test_camera:
        requested.append("Test-Center-High")
    camera_names = [name for name in requested if name in cameras]
    camera_xyz = np.asarray([[cameras[name]["world_position"][axis] / 1000
                              for axis in ("x", "y", "z")] for name in camera_names], np.float32)
    if physics_model:
        belief_xy, belief_cov, belief_modes = infer_ball_belief(
            points, source_index, ball_age, person_t, snapshots, physics_model)
    else:
        belief_xy = ball_xy.copy()
        belief_cov = np.c_[np.full(len(ball_xy), .25, np.float32),
                           np.full(len(ball_xy), .25, np.float32),
                           np.zeros(len(ball_xy), np.float32),
                           np.full(len(ball_xy), .25, np.float32)]
        belief_modes = np.tile(np.asarray([0,1,0,0],np.float32),(len(ball_xy),1))
    # This is a monotonic belief-quality signal, not a calibrated probability.
    # Calibration against held-out gap endpoints is performed before production.
    major_sigma = belief_cov[:, 3]
    uncertainty_quality = 1 / (1 + (major_sigma / 2.0) ** 2)
    temporal_quality = np.exp(-ball_age / 1.5)
    anchor_quality = np.where(ball_observed > 0, np.maximum(ball_source_confidence, .5), 1.0)
    ball_belief_confidence = np.clip(
        uncertainty_quality * temporal_quality * anchor_quality, 0, 1
    ).astype(np.float32)
    return {
        "ball_xy": ball_xy, "ball_v": ball_v, "ball_age": ball_age,
        "ball_observed": ball_observed,
        "ball_source_confidence": ball_source_confidence,
        "ball_belief_confidence": ball_belief_confidence,
        "belief_xy": belief_xy, "belief_cov": belief_cov, "belief_modes":belief_modes,
        "person": summary, "people_xy": people_xy,
        "people_velocity":people_velocity,"people_mask": people_mask,
        "person_age": np.maximum(0, timeline-np.asarray(person_t)[person_index]).astype(np.float32),
        "camera_names": camera_names, "camera_xyz": camera_xyz,
        "camera_xy": camera_xyz[0, :2],
        "field": field, "field_bounds": field_bounds,
        "fps": fps, "bcam": load_bcam(bcam, timeline, sync),
    }


BELIEF_OBSERVATION_SIZE = 54


class VectorReplayEnv:
    def __init__(self, replay: dict, count: int, device: torch.device, episode=600,
                 target_action_scale: float = 10.0,
                 belief_observation: bool = False):
        self.device, self.count, self.episode = device, count, episode
        self.target_action_scale = target_action_scale
        self.belief_observation = belief_observation
        self.ball = torch.from_numpy(replay["ball_xy"]).to(device)
        self.belief = torch.from_numpy(replay["belief_xy"]).to(device)
        self.belief_cov = torch.from_numpy(replay["belief_cov"]).to(device)
        belief_modes=replay.get("belief_modes",np.tile(
            np.asarray([0,1,0,0],np.float32),(len(replay["ball_xy"]),1)))
        self.belief_modes = torch.from_numpy(belief_modes).to(device)
        self.velocity = torch.from_numpy(replay["ball_v"]).to(device)
        self.age = torch.from_numpy(replay["ball_age"]).to(device)
        self.ball_observed = torch.from_numpy(replay["ball_observed"]).to(device)
        self.ball_source_confidence = torch.from_numpy(replay["ball_source_confidence"]).to(device)
        self.ball_belief_confidence = torch.from_numpy(replay["ball_belief_confidence"]).to(device)
        self.person = torch.from_numpy(replay["person"]).to(device)
        self.people_xy = torch.from_numpy(replay["people_xy"]).to(device)
        people_velocity=replay.get("people_velocity",np.zeros_like(replay["people_xy"]))
        self.people_velocity = torch.from_numpy(people_velocity).to(device)
        self.people_mask = torch.from_numpy(replay["people_mask"]).to(device)
        self.person_age = torch.from_numpy(replay["person_age"]).to(device)
        self.bcam = torch.from_numpy(replay["bcam"]).to(device)
        self.camera_nominal = torch.from_numpy(replay["camera_xyz"]).to(device)
        self.field_bounds = torch.from_numpy(replay["field_bounds"]).to(device)
        self.camera_xyz = torch.zeros(count, 3, device=device)
        self.camera = self.camera_xyz[:, :2]
        self.length, self.dt = len(self.ball), 1 / replay["fps"]
        edge=torch.maximum(torch.abs(self.belief[:,0]/52.5),torch.abs(self.belief[:,1]/34.0))
        self.boundary_indices=torch.where(edge>.68)[0]
        replay_speed=torch.linalg.vector_norm(self.velocity,dim=1)
        self.set_piece_indices=torch.where((edge>.78)&(replay_speed<1.5))[0]
        self.index = torch.zeros(count, dtype=torch.long, device=device)
        self.steps = torch.zeros(count, dtype=torch.long, device=device)
        self.target = torch.zeros(count, 2, device=device)
        self.command_target = torch.zeros(count, 2, device=device)
        self.coverage = torch.full((count,), 52.0, device=device)
        self.command_coverage = torch.full((count,), 52.0, device=device)
        self.previous_action = torch.zeros(count, 3, device=device)
        self.target_velocity = torch.zeros(count, 2, device=device)
        self.target_acceleration = torch.zeros(count, 2, device=device)
        self.coverage_velocity = torch.zeros(count, device=device)
        self.coverage_acceleration = torch.zeros(count, device=device)
        self.pan_velocity = torch.zeros(count, device=device)
        self.pan_reversal_score = torch.zeros(count, device=device)
        self.zoom_reversal_score = torch.zeros(count, device=device)
        self.minimum_safe_coverage = torch.full((count,), 30.0, device=device)
        self.safety_coverage_floor = torch.full((count,), 30.0, device=device)
        self.safety_risk = torch.zeros(count, device=device)
        self.safety_hold_remaining = torch.zeros(count, device=device)
        self.bcam_age = torch.full((count,), 2.0, device=device)
        self.bcam_tracking = torch.ones(count, dtype=torch.bool, device=device)
        self.camera_miss_streak = torch.zeros(count, device=device)
        self.sync_offset = torch.zeros(count, device=device)
        self.sync_drift = torch.zeros(count, device=device)
        self.sync_jitter = torch.zeros(count, device=device)
        self.bcam_sample_age = torch.zeros(count, device=device)
        self.camera_type = torch.zeros(count, dtype=torch.long, device=device)
        self.target_speed_limit = torch.full((count,), 8., device=device)
        self.target_accel_limit = torch.full((count,), 6., device=device)
        self.target_jerk_limit = torch.full((count,), 36., device=device)
        self.zoom_speed_limit = torch.full((count,), 5.0, device=device)
        self.zoom_accel_limit = torch.full((count,), 8., device=device)
        self.zoom_jerk_limit = torch.full((count,), 48., device=device)
        self.lens_scale = torch.ones(count, device=device)
        self.lens_bias = torch.zeros(count, device=device)
        self.latency_steps = torch.zeros(count, dtype=torch.long, device=device)
        # Raw, measured camera profile supplied to both dynamics and actor.
        self.dynamics_profile = torch.zeros(count, 14, device=device)
        self.action_history = torch.zeros(count, 25, 3, device=device)
        self.reset(torch.ones(count, dtype=torch.bool, device=device))

    def reset(self, mask):
        amount = int(mask.sum())
        if not amount: return
        upper = self.length - self.episode - 2
        self.index[mask] = (torch.randint(12, upper, (amount,), device=self.device)
                            if upper > 12 else 12)
        if len(self.boundary_indices) and upper > 12:
            curriculum=torch.rand(amount,device=self.device)<.45
            selected=self.boundary_indices[torch.randint(0,len(self.boundary_indices),(amount,),device=self.device)]
            selected=torch.clamp(selected,12,upper-1);current=self.index[mask];current[curriculum]=selected[curriculum];self.index[mask]=current
        if len(self.set_piece_indices) and upper>12:
            set_piece=torch.rand(amount,device=self.device)<.25
            selected=self.set_piece_indices[torch.randint(
                0,len(self.set_piece_indices),(amount,),device=self.device)]
            selected=torch.clamp(selected,12,upper-1);current=self.index[mask]
            current[set_piece]=selected[set_piece];self.index[mask]=current
        camera_index = torch.randint(0, len(self.camera_nominal), (amount,), device=self.device)
        self.camera_type[mask] = camera_index
        perturb = torch.empty(amount, 3, device=self.device).uniform_(-1, 1)
        perturb *= torch.tensor([1.0, 1.0, .5], device=self.device)
        self.camera_xyz[mask] = self.camera_nominal[camera_index] + perturb
        self.steps[mask] = 0; ball = self.belief[self.index[mask]]
        self.target[mask] = ball; self.command_target[mask] = ball
        self.coverage[mask] = 52; self.command_coverage[mask] = 52
        self.previous_action[mask] = 0; self.bcam_age[mask] = 2
        self.target_velocity[mask]=0;self.target_acceleration[mask]=0
        self.coverage_velocity[mask]=0;self.coverage_acceleration[mask]=0
        self.pan_velocity[mask]=0;self.pan_reversal_score[mask]=0;self.zoom_reversal_score[mask]=0
        self.minimum_safe_coverage[mask]=30;self.safety_coverage_floor[mask]=30
        self.safety_risk[mask]=0;self.safety_hold_remaining[mask]=0
        self.bcam_tracking[mask]=True
        self.camera_miss_streak[mask]=0
        self.sync_offset[mask]=torch.empty(amount,device=self.device).uniform_(-.15,.15)
        self.sync_drift[mask]=torch.empty(amount,device=self.device).uniform_(-3/2496,3/2496)
        self.sync_jitter[mask]=torch.randn(amount,device=self.device)*.004
        self.bcam_sample_age[mask]=torch.empty(amount,device=self.device).uniform_(0,1001/60000)
        # Camera-conditioned domain randomization. These values are the same
        # closed-loop quantities produced by the pre-match characterization
        # tool and exposed to the policy as a normalized 14-value vector.
        profile=torch.empty(amount,14,device=self.device)
        profile[:,0].uniform_(.03,.30)    # pan latency s
        profile[:,1].uniform_(2.0,45.0)   # pan + deg/s
        profile[:,2].uniform_(2.0,45.0)   # pan - deg/s
        profile[:,3].uniform_(8.0,140.0)  # pan accel deg/s2
        profile[:,4].uniform_(.04,.35)    # tilt latency s
        profile[:,5].uniform_(1.5,30.0)   # tilt + deg/s
        profile[:,6].uniform_(1.5,30.0)   # tilt - deg/s
        profile[:,7].uniform_(6.0,100.0)  # tilt accel deg/s2
        profile[:,8].uniform_(.05,.50)    # zoom latency s
        profile[:,9].uniform_(2.0,12.0)   # zoom-in coverage m/s
        profile[:,10].uniform_(4.0,22.0)  # zoom-out coverage m/s
        profile[:,11].uniform_(.015,.12)  # feedback delay s
        profile[:,12].uniform_(.05,.25)   # video delay s
        profile[:,13].uniform_(20.0,60.0) # control rate Hz
        self.dynamics_profile[mask]=profile
        current_ball=self.belief[self.index[mask]]
        distance=torch.linalg.vector_norm(current_ball-self.camera_xyz[mask,:2],dim=1)
        mean_pan_speed=(profile[:,1]+profile[:,2])*.5
        self.target_speed_limit[mask]=torch.clamp(
            distance*torch.deg2rad(mean_pan_speed),2.0,30.0)
        self.target_accel_limit[mask]=torch.clamp(
            distance*torch.deg2rad(profile[:,3]),3.0,80.0)
        self.target_jerk_limit[mask]=self.target_accel_limit[mask]*6
        self.zoom_speed_limit[mask]=(profile[:,9]+profile[:,10])*.5
        self.zoom_accel_limit[mask]=self.zoom_speed_limit[mask]*2.0
        self.zoom_jerk_limit[mask]=self.zoom_accel_limit[mask]*6
        self.lens_scale[mask]=torch.empty(amount,device=self.device).uniform_(.95,1.05)
        self.lens_bias[mask]=torch.empty(amount,device=self.device).uniform_(-1.5,1.5)
        total_latency=profile[:,0]+profile[:,11]
        self.latency_steps[mask]=torch.clamp(
            torch.round(total_latency/self.dt).long(),1,self.action_history.shape[1]-1)
        self.action_history[mask]=0
    def baseline(self):
        ball, velocity, age = self.belief[self.index], self.velocity[self.index], self.age[self.index]
        # Compose asymmetrically: preserve the ball probability region, but aim
        # into the player-populated/field-interior side instead of wasting half
        # the frame on empty space beyond the ball.
        people=self.people_xy[self.index];mask=self.people_mask[self.index]
        player_distance=torch.linalg.vector_norm(people-ball[:,None,:],dim=2)
        player_weight=torch.exp(-player_distance/20)*mask
        player_center=(people*player_weight[:,:,None]).sum(1)/torch.clamp(player_weight.sum(1,keepdim=True),min=1e-6)
        toward_play = player_center - ball
        distance = torch.linalg.vector_norm(toward_play, dim=1, keepdim=True)
        field_scale = torch.tensor([52.5, 34.0], device=self.device)
        edge = torch.clamp(torch.max(torch.abs(ball / field_scale), dim=1).values - .25,
                           min=0, max=.75)[:, None] / .75
        pull = toward_play * torch.clamp(8 / torch.clamp(distance, min=1e-6), max=1)
        # Aim ahead of the latest belief.  The old 0.25 s lead was shorter than
        # the combined command latency and head response, so the learned policy
        # could obtain a reasonable reward while visibly trailing fast play.
        speed = torch.linalg.vector_norm(velocity, dim=1, keepdim=True)
        lead_horizon = .38 + .22 * torch.clamp(speed / 12, 0, 1)
        target = ball + velocity * lead_horizon + pull * (.35 + .55 * edge)
        padding = 3.0
        target[:,0] = torch.clamp(target[:,0], self.field_bounds[0]-padding,
                                  self.field_bounds[1]+padding)
        target[:,1] = torch.clamp(target[:,1], self.field_bounds[2]-padding,
                                  self.field_bounds[3]+padding)
        speed = torch.linalg.vector_norm(velocity, dim=1)
        uncertainty = self.belief_cov[self.index, 3]
        belief_confidence=self.ball_belief_confidence[self.index]
        coverage = torch.clamp(40 + speed * .5 + torch.clamp(age, 0, 2) * 10
                               + uncertainty * 1.5 + (1-belief_confidence)*8, 30, 72)
        return target, coverage

    def full_hfov_angle(self):
        """Full horizontal FOV in degrees from camera-server coverage semantics."""
        target = torch.cat((self.target, torch.zeros(self.count, 1, device=self.device)), 1)
        distance = torch.linalg.vector_norm(target - self.camera_xyz, dim=1)
        return torch.rad2deg(2 * torch.atan2(self.coverage / 2,
                                             torch.clamp(distance, min=1e-3)))

    def observation(self):
        ball, velocity, age, person = (value[self.index] for value in
                                       (self.belief, self.velocity, self.age, self.person))
        covariance = self.belief_cov[self.index]
        base_target, base_coverage = self.baseline()
        bcam = self.virtual_bcam(update_age=False)
        observation = torch.cat((ball / torch.tensor([52.5, 34.0], device=self.device),
                          velocity / 30, torch.clamp(age[:, None] / 2, 0, 2),
                          (person[:, :2] - ball) / torch.tensor([52.5, 34.0], device=self.device),
                          person[:, 2:] / 35, (self.target - ball) / 30,
                          (self.coverage[:, None] - 16) / 48, self.previous_action,
                          (base_target - ball) / 15, (base_coverage[:, None] - 16) / 48,
                          self.target_velocity/8,(self.coverage_velocity/6)[:,None],
                          bcam, torch.stack((covariance[:, 0]/20, covariance[:, 1]/20,
                                             covariance[:, 2], torch.exp(-age/2)), dim=1),
                          torch.clamp(self.person_age[self.index,None]/.2,0,2),
                          (ball-self.camera)/torch.tensor([105.,68.],device=self.device),
                          (self.camera_xyz[:,2,None]-10)/20,
                          torch.clamp((self.sync_offset+self.sync_jitter)[:,None]/.15,-2,2),
                          (self.command_target-self.target)/15,
                          ((self.command_coverage-self.coverage)/30)[:,None],
                          self.outside_fraction()[:,None]), dim=1)
        if not self.belief_observation:
            return observation
        sensor_state = torch.stack((self.ball_observed[self.index],
                                    self.ball_source_confidence[self.index],
                                    self.ball_belief_confidence[self.index]), dim=1)
        motion_state = torch.cat((self.target_acceleration/12,
                                  (self.coverage_acceleration/16)[:,None],
                                  self.pan_reversal_score[:,None]/4,
                                  self.zoom_reversal_score[:,None]/4), dim=1)
        recovery_state = torch.stack((self.safety_risk,
                                      self.safety_coverage_floor/76,
                                      (self.safety_hold_remaining>0).float()),dim=1)
        return torch.cat((observation, sensor_state, motion_state,recovery_state), dim=1)

    def structured_observation(self):
        """Return the deployment policy tensor contract for every environment."""
        index=self.index
        ball=self.belief[index];velocity=self.velocity[index]
        covariance=self.belief_cov[index]
        modes=self.belief_modes[index]
        ball_features=torch.cat((
            ball/torch.tensor([52.5,34.0],device=self.device),
            torch.zeros(self.count,1,device=self.device),
            velocity/30,torch.zeros(self.count,1,device=self.device),
            covariance[:,:2]/20,covariance[:,2:3],
            self.ball_belief_confidence[index,None],
            torch.clamp(self.age[index,None]/2,0,2),
            self.ball_observed[index,None],modes),dim=1)

        source_people=self.people_xy[index]
        source_velocity=self.people_velocity[index]
        source_mask=self.people_mask[index]
        selected=min(source_people.shape[1],24)
        people=torch.zeros(self.count,24,2,device=self.device)
        people_velocity=torch.zeros_like(people)
        mask=torch.zeros(self.count,24,device=self.device)
        people[:,:selected]=source_people[:,:selected]
        people_velocity[:,:selected]=source_velocity[:,:selected]
        mask[:,:selected]=source_mask[:,:selected]
        relative_ball=people-ball[:,None,:]
        relative_camera=people-self.camera[:,None,:]
        distance=torch.linalg.vector_norm(relative_ball,dim=2)
        person_age=torch.clamp(self.person_age[index],0,1)[:,None].expand_as(mask)
        persons=torch.cat((
            relative_ball/torch.tensor([52.5,34.0],device=self.device),
            relative_camera/torch.tensor([105.,68.],device=self.device),
            torch.zeros((*people.shape[:2],1),device=self.device),
            people_velocity/12,(distance/120)[:,:,None],
            mask[:,:,None],person_age[:,:,None]),dim=2)
        persons*=mask[:,:,None]

        virtual=self.virtual_bcam(update_age=False)
        bcam=torch.stack((torch.ones(self.count,device=self.device),
                          virtual[:,2],virtual[:,3],virtual[:,4],virtual[:,4],
                          virtual[:,5],virtual[:,6],virtual[:,1]),dim=1)
        base_target,base_coverage=self.baseline()
        camera=torch.cat((
            self.camera_xyz/torch.tensor([105.,68.,30.],device=self.device),
            self.target/torch.tensor([52.5,34.],device=self.device),
            torch.zeros(self.count,1,device=self.device),
            ((self.coverage-16)/60)[:,None],
            self.target_velocity/10,(self.coverage_velocity/10)[:,None],
            self.command_target/torch.tensor([52.5,34.],device=self.device),
            torch.zeros(self.count,1,device=self.device),
            ((self.command_coverage-16)/60)[:,None],
            base_target/torch.tensor([52.5,34.],device=self.device),
            torch.zeros(self.count,1,device=self.device),
            ((base_coverage-16)/60)[:,None],
            torch.full((self.count,1),16/76,device=self.device),
            torch.ones(self.count,1,device=self.device)),dim=1)
        profile=self.dynamics_profile
        dynamics=torch.stack((
            profile[:,0]/.5,profile[:,1]/60,profile[:,2]/60,profile[:,3]/150,
            profile[:,4]/.5,profile[:,5]/40,profile[:,6]/40,profile[:,7]/120,
            profile[:,8]/.6,profile[:,9]/20,profile[:,10]/25,
            profile[:,11]/.2,profile[:,12]/.35,profile[:,13]/60),dim=1)
        return ball_features,persons,mask,bcam,camera,dynamics

    def privileged_observation(self):
        """Simulator-only truth for the asymmetric critic, never the actor."""
        true_ball=self.ball[self.index]
        belief=self.belief[self.index]
        virtual=self.virtual_bcam(update_age=False)
        return torch.cat((
            true_ball/torch.tensor([52.5,34.],device=self.device),
            (true_ball-belief)/20,
            self.velocity[self.index]/30,
            self.belief_cov[self.index,:2]/20,
            virtual[:,:2],self.outside_fraction()[:,None],
            self.safety_risk[:,None]),dim=1)

    def safe_coverage_requirement(self):
        """Coverage needed to contain the short-horizon 3D ball belief.

        The returned risk starts increasing before the current framing becomes
        insufficient, allowing zoom-out to help a lagging pan/tilt head.
        """
        ball=self.belief[self.index]
        velocity=self.velocity[self.index]
        sigma=self.belief_cov[self.index,3]
        camera_xy=self.camera_xyz[:,:2]
        camera_z=self.camera_xyz[:,2]
        required=[]
        for horizon in (0.0,.25,.50):
            predicted_ball=ball+velocity*horizon
            predicted_target=self.target+self.target_velocity*horizon
            ball_vector=predicted_ball-camera_xy
            target_vector=predicted_target-camera_xy
            ball_angle=torch.atan2(ball_vector[:,1],ball_vector[:,0])
            target_angle=torch.atan2(target_vector[:,1],target_vector[:,0])
            angle_error=torch.atan2(torch.sin(ball_angle-target_angle),
                                    torch.cos(ball_angle-target_angle)).abs()
            ball_distance=torch.linalg.vector_norm(ball_vector,dim=1)
            # 2.5 sigma plus a small physical/screen margin. Uncertainty grows
            # over the prediction horizon even when the last 3D sample was fresh.
            uncertainty=2.5*(sigma+.35*horizon)+.5
            uncertainty_angle=torch.atan2(uncertainty,torch.clamp(ball_distance,min=1))
            half_angle=torch.clamp((angle_error+uncertainty_angle)/.88,
                                   max=torch.deg2rad(torch.tensor(38.,device=self.device)))
            target_distance=torch.sqrt(torch.linalg.vector_norm(target_vector,dim=1).square()
                                       +camera_z.square())
            required.append(2*target_distance*torch.tan(half_angle))
        minimum=torch.clamp(torch.stack(required).max(0).values,24,68)
        # Four metres of look-ahead turns an approaching edge into a gradual
        # risk signal instead of an abrupt threshold crossing.
        risk=torch.clamp((minimum-(self.coverage-2))/12,0,1)
        return minimum,risk

    def update_safety_recovery(self):
        minimum,risk=self.safe_coverage_requirement()
        trigger=risk>.55
        self.minimum_safe_coverage=minimum
        self.safety_risk=risk
        self.safety_hold_remaining=torch.where(
            trigger,torch.full_like(self.safety_hold_remaining,.35),
            torch.clamp(self.safety_hold_remaining-self.dt,min=0))
        held=self.safety_hold_remaining>0
        expanded=torch.maximum(self.safety_coverage_floor,minimum)
        # After the hold period the safety floor returns at only 1.25 m/s.
        # A renewed risk immediately raises it again.
        recovering=torch.maximum(minimum,self.safety_coverage_floor-1.25*self.dt)
        self.safety_coverage_floor=torch.where(trigger|held,expanded,recovering)
        self.safety_coverage_floor=torch.clamp(self.safety_coverage_floor,24,76)
        return self.safety_coverage_floor,risk

    def outside_fraction(self):
        """Approximate the screen area that does not project onto the pitch.

        Unlike the legacy horizontal scanline, this samples the complete 16:9
        image. Rays above the ground horizon count as non-pitch screen area.
        """
        target=torch.cat((self.target,torch.zeros(self.count,1,device=self.device)),1)
        forward=target-self.camera_xyz
        forward/=torch.clamp(torch.linalg.vector_norm(forward,dim=1,keepdim=True),min=1e-6)
        right=torch.stack((forward[:,1],-forward[:,0],torch.zeros(self.count,device=self.device)),1)
        right/=torch.clamp(torch.linalg.vector_norm(right,dim=1,keepdim=True),min=1e-6)
        up=torch.linalg.cross(right,forward)
        x=torch.linspace(-1,1,17,device=self.device)
        y=torch.linspace(-1,1,9,device=self.device)
        yy,xx=torch.meshgrid(y,x,indexing="ij")
        xx=xx.flatten();yy=yy.flatten()
        tan_h=torch.tan(torch.deg2rad(self.full_hfov_angle()/2))
        tan_v=tan_h/(16/9)
        rays=(forward[:,None,:]
              +right[:,None,:]*xx[None,:,None]*tan_h[:,None,None]
              +up[:,None,:]*yy[None,:,None]*tan_v[:,None,None])
        hits_ground=rays[:,:,2] < -1e-4
        distance=-self.camera_xyz[:,2,None]/torch.where(
            hits_ground,rays[:,:,2],torch.full_like(rays[:,:,2],-1e-4))
        ground=self.camera_xyz[:,None,:]+rays*distance[:,:,None]
        inside=(hits_ground
                &(ground[:,:,0]>=self.field_bounds[0])
                &(ground[:,:,0]<=self.field_bounds[1])
                &(ground[:,:,1]>=self.field_bounds[2])
                &(ground[:,:,1]<=self.field_bounds[3]))
        return 1-inside.float().mean(1)

    def virtual_bcam(self, update_age: bool):
        elapsed=self.steps.float()*self.dt
        delay=self.sync_offset+self.sync_drift*elapsed+self.sync_jitter
        source_index=torch.clamp(self.index-torch.round(delay/self.dt).long(),0,self.length-1)
        ball_xy=self.ball[source_index]; ball=torch.cat((ball_xy,torch.zeros(self.count,1,device=self.device)),1)
        target=torch.cat((self.target,torch.zeros(self.count,1,device=self.device)),1)
        forward=target-self.camera_xyz;forward=forward/torch.clamp(torch.linalg.vector_norm(forward,dim=1,keepdim=True),min=1e-6)
        right=torch.stack((forward[:,1],-forward[:,0],torch.zeros(self.count,device=self.device)),1);right=right/torch.clamp(torch.linalg.vector_norm(right,dim=1,keepdim=True),min=1e-6)
        up=torch.linalg.cross(right,forward);relative=ball-self.camera_xyz;depth=(relative*forward).sum(1)
        angle=self.full_hfov_angle();tangent=torch.tan(torch.deg2rad(angle/2));x=.5+(relative*right).sum(1)/torch.clamp(depth,min=1e-3)/(2*tangent);y=.5-(relative*up).sum(1)/torch.clamp(depth,min=1e-3)/(2*tangent/(16/9))
        visible=(depth>0)&(x>=0)&(x<=1)&(y>=0)&(y<=1)
        bbox_size=torch.clamp(.22/torch.clamp(depth,min=1)/(2*tangent),0,.2)
        people=self.people_xy[source_index];mask=self.people_mask[source_index]>0
        centers=torch.cat((people,torch.full((*people.shape[:2],1),.9,device=self.device)),2)
        person_relative=centers-self.camera_xyz[:,None,:];person_depth=(person_relative*forward[:,None,:]).sum(2)
        px=.5+(person_relative*right[:,None,:]).sum(2)/torch.clamp(person_depth,min=1e-3)/(2*tangent[:,None]);py=.5-(person_relative*up[:,None,:]).sum(2)/torch.clamp(person_depth,min=1e-3)/(2*tangent[:,None]/(16/9))
        pw=.55/torch.clamp(person_depth,min=1)/(2*tangent[:,None]);ph=1.8/torch.clamp(person_depth,min=1)/(2*tangent[:,None]/(16/9))
        overlap=torch.clamp(1-(px-x[:,None]).abs()/torch.clamp((pw+bbox_size[:,None])/2,min=1e-5),min=0,max=1)*torch.clamp(1-(py-y[:,None]).abs()/torch.clamp((ph+bbox_size[:,None]*(16/9))/2,min=1e-5),min=0,max=1)
        overlap=torch.where(mask&(person_depth<depth[:,None]),overlap,torch.zeros_like(overlap));occlusion=overlap.max(1).values
        edge=torch.maximum((x-.5).abs(),(y-.5).abs())*2;small=torch.clamp((.006-bbox_size)/.006,0,1);weakness=torch.clamp(.55*occlusion+.25*edge+.35*small,0,1)
        if update_age:
            loss_probability=1-torch.pow(1-(.015+.22*weakness),2)
            recover_probability=1-torch.pow(1-.28*(1-weakness),2)
            random=torch.rand(self.count,device=self.device)
            self.bcam_tracking=torch.where(self.bcam_tracking,random>=loss_probability,random<recover_probability)
            self.bcam_tracking&=visible
        detected=visible&self.bcam_tracking
        if update_age:
            self.bcam_age = torch.where(detected, torch.zeros_like(self.bcam_age),
                                        torch.clamp(self.bcam_age + self.dt, max=2))
            self.sync_jitter=torch.randn(self.count,device=self.device)*.004
            self.bcam_sample_age=torch.rand(self.count,device=self.device)*(1001/60000)
        confidence=torch.clamp(.95-.65*weakness,0,1)*detected
        person_visible=mask&(person_depth>0)&(px>=0)&(px<=1)&(py>=0)&(py<=1)
        ball_distance=torch.linalg.vector_norm(people-ball_xy[:,None,:],dim=2)
        player_weight=torch.exp(-ball_distance/20)*person_visible
        player_center_x=(px*player_weight).sum(1)/torch.clamp(player_weight.sum(1),min=1e-6)
        player_center_x=torch.where(player_weight.sum(1)>0,player_center_x,x)
        player_presence=torch.clamp(player_weight.sum(1)/4,0,1)
        return torch.stack((visible.float(),detected.float(),x-.5,y-.5,bbox_size,
                            confidence,torch.clamp((self.bcam_age+self.bcam_sample_age)/2,0,1),
                            player_center_x-.5,player_presence),dim=1)

    def interest_region_metrics(self):
        """Measure relevant-play inclusion and asymmetric empty screen margins.

        No goalkeeper label is required.  A player far from the ball, isolated
        from the player cluster and close to a goal line is treated as a likely
        irrelevant outlier until play approaches that player again.
        """
        ball_xy=self.belief[self.index]
        ball=torch.cat((ball_xy,torch.zeros(self.count,1,device=self.device)),1)
        target=torch.cat((self.target,torch.zeros(self.count,1,device=self.device)),1)
        forward=target-self.camera_xyz
        forward/=torch.clamp(torch.linalg.vector_norm(forward,dim=1,keepdim=True),min=1e-6)
        right=torch.stack((forward[:,1],-forward[:,0],torch.zeros(self.count,device=self.device)),1)
        right/=torch.clamp(torch.linalg.vector_norm(right,dim=1,keepdim=True),min=1e-6)
        up=torch.linalg.cross(right,forward)
        tangent=torch.tan(torch.deg2rad(self.full_hfov_angle()/2))
        people=self.people_xy[self.index];mask=self.people_mask[self.index]>0
        centers=torch.cat((people,torch.full((*people.shape[:2],1),.9,device=self.device)),2)
        relative=centers-self.camera_xyz[:,None,:]
        depth=(relative*forward[:,None,:]).sum(2)
        x=.5+(relative*right[:,None,:]).sum(2)/torch.clamp(depth,min=1e-3)/(2*tangent[:,None])
        y=.5-(relative*up[:,None,:]).sum(2)/torch.clamp(depth,min=1e-3)/(2*tangent[:,None]/(16/9))
        on_screen=mask&(depth>0)&(x>=0)&(x<=1)&(y>=0)&(y<=1)

        ball_distance=torch.linalg.vector_norm(people-ball_xy[:,None,:],dim=2)
        pair_distance=torch.linalg.vector_norm(
            people[:,:,None,:]-people[:,None,:,:],dim=3)
        pair_mask=mask[:,:,None]&mask[:,None,:]
        density=(torch.exp(-pair_distance/10)*pair_mask).sum(2)-mask.float()
        density=torch.clamp(density/6,0,1)
        interest=(.4*torch.exp(-ball_distance/22)+.6*density)*mask
        far_from_play=torch.clamp((ball_distance-18)/28,0,1)
        isolated=1-density
        # Role labels are not present in the current t-cam feed.  Do not infer a
        # goalkeeper from goal-line position; down-weight any player only from
        # role-agnostic evidence that they are both far from play and isolated.
        outlier=far_from_play*isolated*mask
        relevance=interest*(1-.85*outlier)
        total=interest.sum(1)
        relevant_total=relevance.sum(1)
        inclusion=(relevance*on_screen).sum(1)/torch.clamp(relevant_total,min=1e-6)
        inclusion=torch.where(relevant_total>0,inclusion,torch.ones_like(inclusion))

        ball_relative=ball-self.camera_xyz
        ball_depth=(ball_relative*forward).sum(1)
        ball_x=.5+(ball_relative*right).sum(1)/torch.clamp(ball_depth,min=1e-3)/(2*tangent)
        relevant=(relevance>.10)&mask
        left=torch.where(relevant,x,torch.ones_like(x)).min(1).values
        right_edge=torch.where(relevant,x,torch.zeros_like(x)).max(1).values
        left=torch.minimum(left,ball_x);right_edge=torch.maximum(right_edge,ball_x)
        empty_left=torch.clamp(left,0,1)
        empty_right=torch.clamp(1-right_edge,0,1)
        # Roughly 14% screen padding is intentional broadcast headroom.  Only
        # margin beyond it is considered waste.
        excess_left=torch.clamp(empty_left-.14,min=0)
        excess_right=torch.clamp(empty_right-.14,min=0)
        empty_margin_cost=excess_left.square()+excess_right.square()
        outlier_cost=(outlier*on_screen).sum(1)/torch.clamp(mask.sum(1),min=1)

        speed=torch.linalg.vector_norm(self.velocity[self.index],dim=1)
        edge=torch.maximum(torch.abs(ball_xy[:,0]/52.5),torch.abs(ball_xy[:,1]/34.0))
        set_piece_likelihood=(torch.clamp((edge-.68)/.24,0,1)
                              *torch.clamp(1-speed/3,0,1)
                              *torch.clamp(total/2,0,1))
        narrow=torch.clamp((48-self.coverage)/18,0,1)
        isolated_zoom=set_piece_likelihood*(1-inclusion)*narrow
        return (inclusion,set_piece_likelihood,isolated_zoom,empty_left,empty_right,
                empty_margin_cost,outlier_cost)

    def step(self, action):
        base_target, base_coverage = self.baseline()
        pre_action_bcam=self.virtual_bcam(update_age=False)
        pre_action_edge=2*torch.maximum(pre_action_bcam[:,2].abs(),pre_action_bcam[:,3].abs())
        self.action_history[:,1:]=self.action_history[:,:-1].clone();self.action_history[:,0]=action.detach()
        applied=self.action_history[torch.arange(self.count,device=self.device),self.latency_steps]
        self.command_target = base_target + applied[:, :2] * self.target_action_scale
        padding=3.0
        self.command_target[:,0]=torch.clamp(self.command_target[:,0],self.field_bounds[0]-padding,self.field_bounds[1]+padding)
        self.command_target[:,1]=torch.clamp(self.command_target[:,1],self.field_bounds[2]-padding,self.field_bounds[3]+padding)
        # The policy may zoom out freely, but may not defeat the near-ball safety
        # coverage learned by the distance/uncertainty baseline.
        edge_ratio=torch.maximum(torch.abs(self.belief[self.index,0]/52.5),torch.abs(self.belief[self.index,1]/34.0))
        boundary_relief=4*torch.clamp((edge_ratio-.72)/.28,0,1)
        self.command_coverage = torch.maximum(
            torch.clamp(base_coverage * torch.exp(applied[:, 2] * .30), max=76),
            base_coverage-2-boundary_relief)
        safety_floor,safety_risk=self.update_safety_recovery()
        safety_override=safety_floor>self.command_coverage+.05
        # The safety floor is an emergency guard, not a permanent wide-shot
        # preference.  V2's first attempt applied it in moderate-risk frames and
        # converged to ~72 m coverage instead of learning to pan proactively.
        emergency=(pre_action_bcam[:,0]<.5)|(pre_action_edge>.82)
        active_floor=torch.where(emergency,safety_floor,torch.full_like(safety_floor,24))
        self.command_coverage=torch.maximum(self.command_coverage,active_floor)
        desired_target=self.command_target
        desired_coverage=torch.clamp(self.command_coverage*self.lens_scale+self.lens_bias,16,76)
        previous_target=self.target.clone();previous_target_acceleration=self.target_acceleration.clone();previous_coverage_velocity=self.coverage_velocity.clone();previous_coverage_acceleration=self.coverage_acceleration.clone();previous_pan_velocity=self.pan_velocity.clone()
        delta = desired_target - self.target
        desired_velocity=torch.where(
            (torch.linalg.vector_norm(delta,dim=1)<.35)[:,None],torch.zeros_like(delta),delta*1.2)
        speed=torch.linalg.vector_norm(desired_velocity,dim=1,keepdim=True)
        desired_velocity*=torch.clamp(self.target_speed_limit[:,None]/torch.clamp(speed,min=1e-6),max=1)
        desired_acceleration=(desired_velocity-self.target_velocity)/self.dt
        accel_norm=torch.linalg.vector_norm(desired_acceleration,dim=1,keepdim=True)
        desired_acceleration*=torch.clamp(self.target_accel_limit[:,None]/torch.clamp(accel_norm,min=1e-6),max=1)
        acceleration_delta=desired_acceleration-self.target_acceleration
        jerk_norm=torch.linalg.vector_norm(acceleration_delta,dim=1,keepdim=True)
        self.target_acceleration+=acceleration_delta*torch.clamp(
            self.target_jerk_limit[:,None]*self.dt/torch.clamp(jerk_norm,min=1e-6),max=1)
        self.target_velocity+=self.target_acceleration*self.dt
        target_speed=torch.linalg.vector_norm(self.target_velocity,dim=1,keepdim=True)
        self.target_velocity*=torch.clamp(self.target_speed_limit[:,None]/torch.clamp(target_speed,min=1e-6),max=1)
        self.target+=self.target_velocity*self.dt
        zoom_error=desired_coverage-self.coverage
        # Coverage increasing means zooming out. It may use the full motor
        # speed; zoom-in is deliberately limited to 35% to avoid pumping.
        # Profile stores coverage-space rates: increasing coverage is zoom-out.
        directional_zoom_limit=torch.where(
            zoom_error>0,self.dynamics_profile[:,10],self.dynamics_profile[:,9])
        desired_zoom_velocity=torch.where(
            zoom_error.abs()>=1,
            torch.maximum(torch.minimum(zoom_error*.8,directional_zoom_limit),-directional_zoom_limit),
            torch.zeros_like(zoom_error))
        desired_zoom_acceleration=torch.clamp(
            (desired_zoom_velocity-self.coverage_velocity)/self.dt,
            -self.zoom_accel_limit,self.zoom_accel_limit)
        zoom_acceleration_delta=torch.clamp(
            desired_zoom_acceleration-self.coverage_acceleration,
            -self.zoom_jerk_limit*self.dt,self.zoom_jerk_limit*self.dt)
        self.coverage_acceleration+=zoom_acceleration_delta
        self.coverage_velocity=torch.clamp(
            self.coverage_velocity+self.coverage_acceleration*self.dt,
            -self.zoom_speed_limit,self.zoom_speed_limit)
        self.coverage=torch.clamp(self.coverage+self.coverage_velocity*self.dt,16,76)

        ball = self.ball[self.index]
        camera_ball, camera_target = ball - self.camera, self.target - self.camera
        ball_angle = torch.atan2(camera_ball[:, 1], camera_ball[:, 0])
        target_angle = torch.atan2(camera_target[:, 1], camera_target[:, 0])
        error = torch.atan2(torch.sin(ball_angle - target_angle), torch.cos(ball_angle - target_angle)).abs()
        hfov_angle = self.full_hfov_angle()
        normalized = error / torch.deg2rad(hfov_angle / 2)
        visible = (normalized < 1).float()
        distance = torch.linalg.vector_norm(camera_ball, dim=1)
        uncertainty_angle = torch.atan2(2 * self.belief_cov[self.index, 3],
                                        torch.clamp(distance, min=1))
        coverage_ratio = normalized + uncertainty_angle / torch.deg2rad(hfov_angle / 2)
        margin = torch.clamp(1 - coverage_ratio.square(), -2, 1)
        composition_target, _ = self.baseline()
        composition_vector = composition_target - self.camera
        composition_angle = torch.atan2(composition_vector[:, 1], composition_vector[:, 0])
        composition_error = torch.atan2(torch.sin(target_angle-composition_angle),
                                        torch.cos(target_angle-composition_angle)).abs()
        composition_score = 1 - torch.clamp(
            composition_error / torch.deg2rad(hfov_angle / 4), 0, 2).square()
        zoom_score = 1 - torch.clamp((self.coverage - base_coverage).abs() / 20, 0, 2).square()
        tightness = (76 - self.coverage) / 60 * visible
        smooth = (action - self.previous_action).square().sum(1)
        old_vector=previous_target-self.camera;new_vector=self.target-self.camera;old_angle=torch.atan2(old_vector[:,1],old_vector[:,0]);new_angle=torch.atan2(new_vector[:,1],new_vector[:,0]);self.pan_velocity=torch.atan2(torch.sin(new_angle-old_angle),torch.cos(new_angle-old_angle))/self.dt
        pan_accel=(self.pan_velocity-previous_pan_velocity)/self.dt;zoom_accel=(self.coverage_velocity-previous_coverage_velocity)/self.dt
        pan_reversed=(self.pan_velocity*previous_pan_velocity<0)&(self.pan_velocity.abs()>torch.deg2rad(torch.tensor(.15,device=self.device)))&(previous_pan_velocity.abs()>torch.deg2rad(torch.tensor(.15,device=self.device)))
        zoom_reversed=(self.coverage_velocity*previous_coverage_velocity<0)&(self.coverage_velocity.abs()>.1)&(previous_coverage_velocity.abs()>.1)
        decay=math.exp(-self.dt/1.0)
        self.pan_reversal_score=self.pan_reversal_score*decay+pan_reversed.float()
        self.zoom_reversal_score=self.zoom_reversal_score*decay+zoom_reversed.float()
        stale = torch.clamp(self.age[self.index] - .15, min=0)
        virtual_bcam = self.virtual_bcam(update_age=True)
        camera_visible=virtual_bcam[:,0]
        screen_edge=2*torch.maximum(virtual_bcam[:,2].abs(),virtual_bcam[:,3].abs())
        imminent_miss_risk=torch.clamp((screen_edge-.65)/.35,0,1)
        self.camera_miss_streak=torch.where(
            camera_visible>0,torch.zeros_like(self.camera_miss_streak),
            self.camera_miss_streak+self.dt)
        detector_miss=camera_visible*(1-virtual_bcam[:,1])
        outside=self.outside_fraction()
        (interest_inclusion,set_piece_likelihood,isolated_zoom,empty_left_margin,
         empty_right_margin,empty_margin_cost,
         irrelevant_outlier_cost)=self.interest_region_metrics()
        # Balance the ball with the nearby on-screen play instead of centering
        # the ball and leaving a large empty half of the frame.
        screen_center=.45*virtual_bcam[:,2]+.55*virtual_bcam[:,7]*virtual_bcam[:,8]
        screen_balance=1-torch.clamp(screen_center.abs()/.20,0,2).square()
        target_jerk=torch.linalg.vector_norm((self.target_acceleration-previous_target_acceleration)/self.dt,dim=1)
        zoom_jerk=(self.coverage_acceleration-previous_coverage_acceleration).abs()/self.dt
        motion_penalty=(.08*(self.pan_velocity/torch.deg2rad(torch.tensor(8.,device=self.device)))**2
                        +.12*(pan_accel/torch.deg2rad(torch.tensor(25.,device=self.device)))**2
                        +.18*(self.coverage_velocity/6)**2+.25*(zoom_accel/10)**2
                        +.08*(target_jerk/40)**2+.10*(zoom_jerk/60)**2
                        +.12*self.pan_reversal_score+.15*self.zoom_reversal_score)
        # Give the actor an immediate learning signal for actions that recover a
        # ball which is near an edge or already outside.  Waiting only for the
        # delayed visibility reward caused the V1 actor to collapse to a nearly
        # constant residual over the baseline.
        edge_recovery=torch.clamp((pre_action_edge-.65)/.25,0,1)
        recovery_risk=torch.maximum(edge_recovery,1-pre_action_bcam[:,0])
        predicted_ball=self.belief[self.index]+self.velocity[self.index]*.55
        anticipation_error=torch.linalg.vector_norm(self.command_target-predicted_ball,dim=1)
        anticipation_score=torch.exp(-anticipation_error/8)
        zoom_out_intent=torch.clamp((self.command_coverage-self.coverage)/18,0,1)
        recovery_score=recovery_risk*(4.5*anticipation_score+1.25*zoom_out_intent)
        excess_coverage=torch.clamp((self.coverage-base_coverage-4)/12,min=0).square()
        # Natural-motion costs remain active in ordinary play, but must not make
        # a slow miss look preferable to a decisive recovery move.
        effective_motion_penalty=motion_penalty*(1-.85*recovery_risk)
        # Penalize danger before the ball leaves the frame and escalate a
        # continuous miss.  V2B's average visibility hid a two-second loss on
        # the slower Goalpost-R camera.
        lost=(1-camera_visible)*(18.0+12.0*torch.clamp(
            self.camera_miss_streak/1.5,0,1))+8.0*imminent_miss_risk.square()+detector_miss
        reward = 4.5 * margin + 1.20*screen_balance + .45 * composition_score + .35 * zoom_score + .10 * tightness + .4 * virtual_bcam[:, 1] +.70*interest_inclusion+1.25*set_piece_likelihood*interest_inclusion-2.5*isolated_zoom-6.0*empty_margin_cost-1.5*irrelevant_outlier_cost + recovery_score - 1.0*safety_risk - 2.5*excess_coverage - lost - 11.0*outside - 8.0*outside.square() - .05 * smooth - effective_motion_penalty - .18 * stale * (self.coverage < 34).float()
        self.previous_action = action.detach().clone()
        self.index += 1; self.steps += 1
        done = (self.steps >= self.episode) | (self.index >= self.length - 2)
        info = {"visible": camera_visible.clone(), "horizontal_visible":visible,
                "camera_miss":(1-camera_visible).clone(),
                "camera_miss_streak":self.camera_miss_streak.clone(),
                "imminent_miss_risk":imminent_miss_risk.clone(),
                "detector_miss":detector_miss.clone(), "coverage": self.coverage.clone(),
                "hfov_angle": hfov_angle.clone(), "angle_error": torch.rad2deg(error),
                "bcam_detected": virtual_bcam[:,1].clone(),
                "bcam_confidence": virtual_bcam[:,5].clone(),
                "outside_fraction":outside.clone(),
                "pan_reversal_score":self.pan_reversal_score.clone(),
                "zoom_reversal_score":self.zoom_reversal_score.clone(),
                "target_jerk":target_jerk.clone(),"zoom_jerk":zoom_jerk.clone(),
                "minimum_safe_coverage":self.minimum_safe_coverage.clone(),
                "safety_coverage_floor":self.safety_coverage_floor.clone(),
                "safety_risk":safety_risk.clone(),
                "safety_override":safety_override.float().clone(),
                "recovery_risk":recovery_risk.clone(),
                "anticipation_score":anticipation_score.clone(),
                "zoom_out_intent":zoom_out_intent.clone(),
                "interest_inclusion":interest_inclusion.clone(),
                "empty_left_margin":empty_left_margin.clone(),
                "empty_right_margin":empty_right_margin.clone(),
                "empty_margin_cost":empty_margin_cost.clone(),
                "irrelevant_outlier_cost":irrelevant_outlier_cost.clone(),
                "set_piece_likelihood":set_piece_likelihood.clone(),
                "isolated_zoom":isolated_zoom.clone(),
                "command_target":self.command_target.clone(),"command_coverage":self.command_coverage.clone()}
        self.reset(done)
        return self.observation(), reward, done, info
