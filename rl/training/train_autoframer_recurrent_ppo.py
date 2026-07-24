#!/usr/bin/env python3
"""Train the new scratch temporal learned-autoframer with recurrent PPO.

This is the authoritative trainer for new models and starts from scratch. The actor
uses exactly the structured tensor contract consumed by
``FramingPolicyRuntime``; a training-only asymmetric critic receives simulator
truth. PPO minibatches preserve complete rollout sequences so GRU parameters are
optimized through time rather than treating hidden states as flat features.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from rl.runtime.policy_model import (
    AsymmetricValueNetwork,
    HIDDEN_SIZE,
    TemporalAutoframerPolicy,
)
from rl.tracking import RunTracker


def load_environment_module():
    path = Path(__file__).with_name("framing_environment.py")
    spec = importlib.util.spec_from_file_location("framing_environment", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def gaussian_log_prob(mean: torch.Tensor, log_std: torch.Tensor,
                      raw_action: torch.Tensor) -> torch.Tensor:
    """Gaussian log probability before the deterministic tanh actuator map."""
    std = log_std.exp()
    return (-.5 * (((raw_action-mean)/std).square()
                   +2*log_std+math.log(2*math.pi))).sum(-1)


class RecurrentActorCritic(nn.Module):
    """Train-time container; only ``actor`` is exported for deployment."""

    def __init__(self, privileged_features: int = 12):
        super().__init__()
        self.actor = TemporalAutoframerPolicy()
        self.critic = AsymmetricValueNetwork(privileged_features)
        self.log_std = nn.Parameter(torch.full((3,), -.7))


def fixed_evaluation(model, environment, replay, device, steps: int,
                     scenarios_per_camera: int, target_action_scale: float) -> dict:
    """Evaluate deterministic actions on repeatable camera/time scenarios."""
    camera_count=len(replay["camera_names"])
    count=camera_count*scenarios_per_camera
    cpu_rng=torch.random.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None
    torch.manual_seed(9127)
    try:
        evaluation=environment.VectorReplayEnv(
            replay,count,device,episode=steps+2,
            target_action_scale=target_action_scale)
        latest_start=max(len(replay["ball_xy"])-steps-3,31)
        starts=np.linspace(30,latest_start,scenarios_per_camera).round().astype(np.int64)
        starts=np.tile(starts,camera_count)
        camera_indices=np.repeat(np.arange(camera_count),scenarios_per_camera)
        evaluation.index[:]=torch.as_tensor(starts,device=device)
        evaluation.camera_type[:]=torch.as_tensor(camera_indices,device=device)
        evaluation.camera_xyz[:]=evaluation.camera_nominal[evaluation.camera_type]
        initial_ball=evaluation.belief[evaluation.index]
        evaluation.target[:]=initial_ball;evaluation.command_target[:]=initial_ball
        evaluation.coverage[:]=52;evaluation.command_coverage[:]=52
        evaluation.sync_offset[:]=0;evaluation.sync_drift[:]=0
        evaluation.sync_jitter[:]=0;evaluation.bcam_sample_age[:]=0
        evaluation.lens_scale[:]=1;evaluation.lens_bias[:]=0
        hidden=torch.zeros(count,HIDDEN_SIZE,device=device)
        rewards=[];visible=[];outside=[];camera_miss=[]
        pan_reversal=[];zoom_reversal=[];safety=[];anticipation=[];recovery=[]
        empty_left=[];empty_right=[];empty_cost=[];relevant_inclusion=[];outlier_cost=[]
        miss_streak=torch.zeros(count,device=device);maximum_streak=torch.zeros_like(miss_streak)
        camera_visible=torch.zeros(camera_count,device=device)
        camera_outside=torch.zeros(camera_count,device=device)
        camera_samples=torch.zeros(camera_count,device=device)
        with torch.inference_mode():
            for _ in range(steps):
                observation=evaluation.structured_observation()
                mean,hidden=model.actor.forward_latent(*observation,hidden)
                _,reward,done,info=evaluation.step(torch.tanh(mean))
                hidden=hidden*((~done).float()[:,None]);rewards.append(reward)
                visible.append(info["visible"]);outside.append(info["outside_fraction"])
                camera_miss.append(info["camera_miss"])
                pan_reversal.append(info["pan_reversal_score"])
                zoom_reversal.append(info["zoom_reversal_score"])
                safety.append(info["safety_override"])
                anticipation.append(info["anticipation_score"])
                recovery.append(info["recovery_risk"])
                empty_left.append(info["empty_left_margin"])
                empty_right.append(info["empty_right_margin"])
                empty_cost.append(info["empty_margin_cost"])
                relevant_inclusion.append(info["interest_inclusion"])
                outlier_cost.append(info["irrelevant_outlier_cost"])
                miss_streak=(miss_streak+1)*info["camera_miss"]
                maximum_streak=torch.maximum(maximum_streak,miss_streak)
                camera_visible.scatter_add_(0,evaluation.camera_type,info["visible"])
                camera_outside.scatter_add_(0,evaluation.camera_type,info["outside_fraction"])
                camera_samples.scatter_add_(0,evaluation.camera_type,torch.ones_like(info["visible"]))
        outside_tensor=torch.cat(outside)
        by_camera={name:{
            "visible":float(camera_visible[index]/camera_samples[index].clamp_min(1)),
            "outside_fraction":float(camera_outside[index]/camera_samples[index].clamp_min(1)),
        } for index,name in enumerate(replay["camera_names"])}
        worst_camera_visible=min((item["visible"] for item in by_camera.values()),default=0)
        return {
            "eval_reward":float(torch.stack(rewards).mean()),
            "eval_visible":float(torch.cat(visible).mean()),
            "eval_camera_miss":float(torch.cat(camera_miss).mean()),
            "eval_outside_fraction":float(outside_tensor.mean()),
            "eval_outside_p95":float(torch.quantile(outside_tensor,.95)),
            "eval_max_miss_s":float(maximum_streak.max()*evaluation.dt),
            "eval_pan_reversal":float(torch.cat(pan_reversal).mean()),
            "eval_zoom_reversal":float(torch.cat(zoom_reversal).mean()),
            "eval_safety_override":float(torch.cat(safety).float().mean()),
            "eval_anticipation":float(torch.cat(anticipation).mean()),
            "eval_recovery_risk":float(torch.cat(recovery).mean()),
            "eval_empty_left_margin":float(torch.cat(empty_left).mean()),
            "eval_empty_right_margin":float(torch.cat(empty_right).mean()),
            "eval_empty_margin_cost":float(torch.cat(empty_cost).mean()),
            "eval_relevant_player_inclusion":float(torch.cat(relevant_inclusion).mean()),
            "eval_irrelevant_outlier_cost":float(torch.cat(outlier_cost).mean()),
            "eval_cameras":by_camera,
            "eval_worst_camera_visible":worst_camera_visible,
        }
    finally:
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:torch.cuda.set_rng_state(cuda_rng,device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--field-config", type=Path, required=True)
    parser.add_argument("--bcam", type=Path, required=True)
    parser.add_argument("--sync", type=Path, required=True)
    parser.add_argument("--physics-ball-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--rollout", type=int, default=64)
    parser.add_argument("--env-minibatch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--target-action-scale", type=float, default=10.0)
    parser.add_argument("--tracking-dir", type=Path,
                        help="Dashboard event directory (default: beside output model)")
    parser.add_argument("--checkpoint-every", type=int, default=25,
                        help="Save a resumable training snapshot every N updates; 0 disables")
    parser.add_argument("--resume", type=Path,
                        help="Resume model/optimizer state from a trainer checkpoint")
    parser.add_argument("--eval-every", type=int, default=5,
                        help="Run deterministic validation every N updates")
    parser.add_argument("--eval-steps", type=int, default=120)
    parser.add_argument("--eval-scenarios", type=int, default=3,
                        help="Fixed time windows per camera")
    args = parser.parse_args()
    if args.rollout < 2 or args.envs < 1:
        parser.error("rollout must be >=2 and envs must be positive")

    torch.manual_seed(args.seed);np.random.seed(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tracking_dir=(args.tracking_dir or
                  args.output.parent/(args.output.stem+"-training"))
    tracker=RunTracker(tracking_dir, {
        "model":"camera_conditioned_autoframer_ppo_v3", "device":str(device),
        "updates":args.updates, "envs":args.envs, "rollout":args.rollout,
        "epochs":args.epochs, "env_minibatch":args.env_minibatch,
        "learning_rate":args.learning_rate, "seed":args.seed,
        "target_action_scale":args.target_action_scale,
        "samples_per_update":args.envs*args.rollout,
        "output":str(args.output),
    })
    print(f"tracking: {tracking_dir}")
    environment=load_environment_module()
    replay=environment.build_replay(
        args.index,args.field_config,args.bcam,args.sync,args.physics_ball_model)
    evaluation_replay={**replay}
    _,scene_cameras=environment.simulator.load_scene_config(args.field_config)
    if "Test-Center-High" in scene_cameras and "Test-Center-High" not in replay["camera_names"]:
        camera=scene_cameras["Test-Center-High"]
        evaluation_replay["camera_names"]=[*replay["camera_names"],"Test-Center-High"]
        extra=np.asarray([[camera["world_position"][axis]/1000
                           for axis in ("x","y","z")]],np.float32)
        evaluation_replay["camera_xyz"]=np.concatenate((replay["camera_xyz"],extra))
    env=environment.VectorReplayEnv(
        replay,args.envs,device,target_action_scale=args.target_action_scale)
    model=RecurrentActorCritic().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.learning_rate)
    start_update=0
    if args.resume:
        checkpoint=torch.load(args.resume,map_location=device,weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_update=int(checkpoint["update"])
        print(f"resuming: {args.resume} after update {start_update}",flush=True)
    gamma,gae_lambda,clip=.99,.95,.2
    hidden=torch.zeros(args.envs,HIDDEN_SIZE,device=device)
    metric_keys=("visible","camera_miss","detector_miss","outside_fraction",
                 "coverage","pan_reversal_score","zoom_reversal_score",
                 "safety_override","interest_inclusion","set_piece_likelihood",
                 "isolated_zoom","recovery_risk","anticipation_score",
                 "zoom_out_intent","empty_left_margin","empty_right_margin",
                 "empty_margin_cost","irrelevant_outlier_cost",
                 "camera_miss_streak","imminent_miss_risk")
    last_metrics={key:0.0 for key in metric_keys}
    last_reward=0.0
    best_evaluation=-math.inf

    for update in range(start_update,args.updates):
        update_started=time.monotonic()
        initial_hidden=hidden.detach().clone()
        structured=[[] for _ in range(6)]
        privileged=[];raw_actions=[];old_logp=[];rewards=[];dones=[];values=[]
        rollout_metrics={key:[] for key in metric_keys}
        for _ in range(args.rollout):
            observation=env.structured_observation()
            privileged_observation=env.privileged_observation()
            with torch.no_grad():
                mean,next_hidden=model.actor.forward_latent(*observation,hidden)
                raw=mean+model.log_std.exp()*torch.randn_like(mean)
                action=torch.tanh(raw)
                value=model.critic(next_hidden,privileged_observation)
                logp=gaussian_log_prob(mean,model.log_std,raw)
            _,reward,done,info=env.step(action)
            for destination,value_tensor in zip(structured,observation):
                destination.append(value_tensor)
            privileged.append(privileged_observation);raw_actions.append(raw)
            old_logp.append(logp);rewards.append(reward);dones.append(done);values.append(value)
            for key in metric_keys:rollout_metrics[key].append(float(info[key].mean()))
            hidden=next_hidden.detach()*((~done).float()[:,None])

        next_observation=env.structured_observation()
        next_privileged=env.privileged_observation()
        with torch.no_grad():
            _,next_hidden=model.actor.forward_latent(*next_observation,hidden)
            next_value=model.critic(next_hidden,next_privileged)
        advantage=torch.zeros(args.envs,device=device);advantages=[]
        for step in reversed(range(args.rollout)):
            mask=(~dones[step]).float()
            following=next_value if step==args.rollout-1 else values[step+1]
            delta=rewards[step]+gamma*following*mask-values[step]
            advantage=delta+gamma*gae_lambda*mask*advantage
            advantages.append(advantage)
        advantages=torch.stack(list(reversed(advantages)))
        returns=advantages+torch.stack(values)
        advantages=(advantages-advantages.mean())/(advantages.std()+1e-6)
        inputs=[torch.stack(value) for value in structured]
        privileged_tensor=torch.stack(privileged)
        raw_tensor=torch.stack(raw_actions);old_logp_tensor=torch.stack(old_logp)
        done_tensor=torch.stack(dones)

        optimizer_metrics={key:[] for key in (
            "policy_loss","value_loss","approx_kl","clip_fraction",
            "entropy","grad_norm")}
        for _ in range(args.epochs):
            for selected in torch.randperm(args.envs,device=device).split(args.env_minibatch):
                sequence_hidden=initial_hidden[selected]
                sequence_mean=[];sequence_value=[]
                for step in range(args.rollout):
                    step_input=[value[step,selected] for value in inputs]
                    mean,sequence_hidden=model.actor.forward_latent(
                        *step_input,sequence_hidden)
                    value=model.critic(sequence_hidden,privileged_tensor[step,selected])
                    sequence_mean.append(mean);sequence_value.append(value)
                    sequence_hidden=sequence_hidden*((~done_tensor[step,selected]).float()[:,None])
                mean=torch.stack(sequence_mean);value=torch.stack(sequence_value)
                logp=gaussian_log_prob(mean,model.log_std,raw_tensor[:,selected])
                ratio=torch.exp(logp-old_logp_tensor[:,selected])
                selected_advantage=advantages[:,selected]
                policy_loss=-torch.minimum(
                    ratio*selected_advantage,
                    torch.clamp(ratio,1-clip,1+clip)*selected_advantage).mean()
                value_loss=.5*(value-returns[:,selected]).square().mean()
                entropy_loss=-model.log_std.sum()*.002
                loss=policy_loss+.5*value_loss+entropy_loss
                optimizer.zero_grad(set_to_none=True);loss.backward()
                grad_norm=nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
                with torch.no_grad():
                    optimizer_metrics["policy_loss"].append(float(policy_loss))
                    optimizer_metrics["value_loss"].append(float(value_loss))
                    optimizer_metrics["approx_kl"].append(float(
                        (old_logp_tensor[:,selected]-logp).mean()))
                    optimizer_metrics["clip_fraction"].append(float(
                        ((ratio-1).abs()>clip).float().mean()))
                    optimizer_metrics["entropy"].append(float(
                        (model.log_std+.5*math.log(2*math.pi*math.e)).sum()))
                    optimizer_metrics["grad_norm"].append(float(grad_norm))

        last_reward=float(torch.stack(rewards).mean())
        last_metrics={key:float(np.mean(value)) for key,value in rollout_metrics.items()}
        optimization={key:float(np.mean(value)) for key,value in optimizer_metrics.items()}
        update_seconds=time.monotonic()-update_started
        telemetry={
            "mean_reward":last_reward, **last_metrics, **optimization,
            "update_seconds":update_seconds,
            "samples_per_s":args.envs*args.rollout/max(update_seconds,1e-6),
            "learning_rate":optimizer.param_groups[0]["lr"],
            "action_std":float(model.log_std.detach().exp().mean()),
        }
        if device.type=="cuda":
            telemetry.update({
                "gpu_allocated_mb":torch.cuda.memory_allocated()/1024**2,
                "gpu_reserved_mb":torch.cuda.memory_reserved()/1024**2,
                "gpu_max_allocated_mb":torch.cuda.max_memory_allocated()/1024**2,
            })
        should_evaluate=(args.eval_every>0 and
                         ((update+1)%args.eval_every==0 or update==args.updates-1))
        if should_evaluate:
            evaluation_metrics=fixed_evaluation(
                model,environment,evaluation_replay,device,
                args.eval_steps,args.eval_scenarios,args.target_action_scale)
            telemetry.update(evaluation_metrics)
            # Operational priorities select BEST: retain the ball first, avoid
            # long miss streaks and pitch exterior second, then prefer stable
            # movement.  Mean reward alone selected an almost-static V1 actor.
            evaluation_score=(
                120*evaluation_metrics["eval_visible"]
                -18*evaluation_metrics["eval_max_miss_s"]
                -45*evaluation_metrics["eval_outside_fraction"]
                -3*evaluation_metrics["eval_pan_reversal"]
                -3*evaluation_metrics["eval_zoom_reversal"]
                +4*evaluation_metrics["eval_anticipation"]
                +8*evaluation_metrics["eval_relevant_player_inclusion"]
                -18*evaluation_metrics["eval_empty_margin_cost"]
                -8*evaluation_metrics["eval_irrelevant_outlier_cost"]
                +80*evaluation_metrics["eval_worst_camera_visible"]
                -12*evaluation_metrics["eval_max_miss_s"])
            telemetry["eval_selection_score"]=evaluation_score
            if evaluation_score>best_evaluation:
                best_evaluation=evaluation_score
                best=tracking_dir/"checkpoints"/"best.pt"
                best.parent.mkdir(parents=True,exist_ok=True)
                torch.save({"update":update+1,"model":model.state_dict(),
                            "optimizer":optimizer.state_dict(),
                            "evaluation":evaluation_metrics,
                            "configuration":vars(args)},best)
                telemetry["best_checkpoint"]=str(best)
                telemetry["best_eval_reward"]=best_evaluation
        if args.checkpoint_every>0 and ((update+1)%args.checkpoint_every==0):
            checkpoint=tracking_dir/"checkpoints"/f"update-{update+1:06d}.pt"
            checkpoint.parent.mkdir(parents=True,exist_ok=True)
            torch.save({"update":update+1,"model":model.state_dict(),
                        "optimizer":optimizer.state_dict(),"configuration":vars(args)},checkpoint)
            telemetry["checkpoint"]=str(checkpoint)
        tracker.record(update+1,telemetry)
        if update%5==0 or update==args.updates-1:
            print(f"update {update+1:03d}/{args.updates} reward={last_reward:.4f} "
                  f"visible={last_metrics['visible']:.4f} "
                  f"outside={last_metrics['outside_fraction']:.4f} "
                  f"coverage={last_metrics['coverage']:.2f}m")

    actor=model.actor.cpu().eval();scripted=torch.jit.script(actor)
    args.output.parent.mkdir(parents=True,exist_ok=True);scripted.save(str(args.output))
    report={
        "model":"camera_conditioned_autoframer_ppo_v3",
        "initialization":"scratch","device":str(device),
        "policy_contract":"camera_conditioned_autoframer.v2",
        "inputs":{"ball":16,"persons":[24,10],"bcam":8,"camera":20,
                  "dynamics":14,"hidden":64},
        "output":{"action":3,"next_hidden":64},
        "training_cameras":replay["camera_names"],"holdout_cameras":["Test-Center-High"],
        "updates":args.updates,"parallel_envs":args.envs,"rollout":args.rollout,
        "sequence_bptt":True,
        "last_rollout":{"mean_reward":last_reward,**last_metrics},
    }
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    tracker.finish("completed", report)
    print(json.dumps(report,indent=2));return 0


if __name__=="__main__":
    raise SystemExit(main())
