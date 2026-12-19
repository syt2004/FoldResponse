"""Binary-pipe inference server; keeps PyTorch out of the native physics process."""
import argparse
import os
import json
import pickle
import struct
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from fold_env.shared_diffusion import DiffusionActor
from fold_env.policy_rng_checkpoint import snapshot_actor_rng, state_digest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('--device',default='cpu')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--return-command',action='store_true',help='Expose learned target to the explicitly declared hybrid decoder')
    p.add_argument('--trace-plans',type=Path,help='Diagnostic latest exact history, RNG and predicted plan; no action changes')
    p.add_argument('--held-execution',help='Explicit runtime-only learned chunk execution contract as JSON')
    p.add_argument('--free-execution',help='Explicit runtime-only open-hand chunk execution contract as JSON')
    p.add_argument('--release-execution',help='Explicit bounded release eligibility alignment as JSON')
    p.add_argument('--regression-runtime',type=Path,help='Explicit frozen accepted-case inference profile')
    p.add_argument('--command-timing',help='Explicit bounded waypoint timing contract as JSON')
    p.add_argument('--execution-dt',type=float,help='Simplified execution clock; preserves trained observation period')
    p.add_argument('--joint-velocity-observation',choices=['captured_zero'],
                   help='Use the trained physical-zero velocity mask for captured hands')
    p.add_argument('--joint-speed-limit-rad-s',type=float,
                   help='Explicit decoder-only joint speed cap; wrist limits and model stay fixed')
    p.add_argument('--initial-rng-state',type=Path,
                   help='Restore the explicitly verified released-boundary generator stream')
    a=p.parse_args()
    torch.set_num_threads(1)
    actor=DiffusionActor(a.checkpoint,a.device,a.seed,
                         held_execution=json.loads(a.held_execution) if a.held_execution else None,
                         free_execution=json.loads(a.free_execution) if a.free_execution else None,
                         joint_velocity_observation=a.joint_velocity_observation,
                         joint_speed_limit_rad_s=a.joint_speed_limit_rad_s,
                         release_execution=json.loads(a.release_execution) if a.release_execution else None,
                         regression_runtime=json.loads(a.regression_runtime.read_text()) if a.regression_runtime else None,
                         command_timing=json.loads(a.command_timing) if a.command_timing else None,
                         execution_dt=a.execution_dt)
    initial_rng_digest=None
    if a.initial_rng_state is not None:
        state=np.load(a.initial_rng_state,allow_pickle=False)
        initial_rng_digest=state_digest(state)
        actor.generator.set_state(torch.as_tensor(state))
        if state_digest(actor.generator.get_state().numpy())!=initial_rng_digest:
            raise ValueError('Generator state restore differs')
    if os.environ.get('FOLD_FAST_DDIM')=='1' and actor.device.type=='cuda':
        actor.model.frozen_samplers={}
    last_trace_tick=None
    source,destination=sys.stdin.buffer,sys.stdout.buffer
    while True:
        header=source.read(8)
        if not header:break
        payload=source.read(struct.unpack('<Q',header)[0]);observation=pickle.loads(payload)
        if isinstance(observation,dict) and set(observation)=={'_actor_control'}:
            if observation['_actor_control']!='get_rng_state_v1':
                raise ValueError('Unknown actor control request')
            result=snapshot_actor_rng(actor)
        elif observation is None:
            actor.reset()
            last_trace_tick=None
            result=dict(architecture=actor.saved['architecture'],step=actor.saved['step'],
                        observation_stride=actor.config['control_stride'],
                        inference_prediction_steps=actor.config['prediction_steps'],
                        frozen_regression_runtime=bool(a.regression_runtime),
                        regression_history_extension=actor.config.get('_regression_history_extension'),
                        control_contract=actor.control_contract,shapes=actor.saved['shapes'],
                        adaptive_release_execution=actor.config.get('adaptive_release_execution'),
                        adaptive_held_execution=actor.held_execution,
                        adaptive_free_execution=actor.free_execution,
                        command_timing=actor.config.get('command_timing'),
                        deployment_limits=actor.config.get('deployment_limits'),
                        joint_speed_limit_rad_s=a.joint_speed_limit_rad_s,
                        initial_rng_state_sha256=initial_rng_digest,
                        joint_velocity_observation=actor.config.get('joint_velocity_observation'))
        else:
            context=None
            if isinstance(observation,tuple):
                observation,context=observation
            before_rng=actor.generator.get_state().numpy().copy() if a.trace_plans else None
            result=actor.act(observation,execution_context=context)
            if a.trace_plans and actor.plan_metadata.get('tick')!=last_trace_tick:
                last_trace_tick=actor.plan_metadata['tick']
                a.trace_plans.parent.mkdir(parents=True,exist_ok=True)
                temp=a.trace_plans.with_suffix('.tmp.npz')
                write_trace=np.savez if os.environ.get('FOLD_GEOMETRY_BOUNDS')=='1' else np.savez_compressed
                write_trace(temp,normalized_history=np.stack(actor.history),
                    normalized_commands=actor.chunk,rng_state=before_rng,
                    goal_world_frame=observation['goal_world_frame'],
                    plan_metadata_json=json.dumps(actor.plan_metadata),
                    joint_velocity_observation_json=json.dumps(actor.config.get('joint_velocity_observation')),
                    deployment_limits_json=json.dumps(actor.config.get('deployment_limits')),
                    source_policy=str(Path(a.checkpoint).resolve()))
                temp.replace(a.trace_plans)
            if a.return_command:result=(*result,actor.command.copy())
            if actor.config.get('adaptive_release_execution'):
                result=(*result,dict(actor.plan_metadata))
        payload=pickle.dumps(result,protocol=4)
        destination.write(struct.pack('<Q',len(payload))+payload);destination.flush()
