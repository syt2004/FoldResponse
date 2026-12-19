"""Train one policy on every training work; checkpoint and enqueue physical evals."""
import argparse
import atexit
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from fold_env.bcrnn import atomic_save
from fold_env.dataset_contracts import _native_control
from fold_env.diffusion_data import ChunkData, DeviceChunkData
from fold_env.shared_diffusion import SharedDiffusion
from fold_env.shared_evaluation import write_plan
from fold_env.training_phase import RunPhaseLock, require_latest_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/shared_diffusion_v1.json')
    p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--train-seconds', type=float,
                   help='End this continuation after this much training-loop wall time, preserving all state')
    update_time = p.add_mutually_exclusive_group()
    update_time.add_argument('--update-seconds', type=float,
                   help='Cumulative time in minibatch updates, excluding reviews and checkpoint writes')
    update_time.add_argument('--minimum-update-seconds', type=float,
                   help='Minimum update time before a plateau can end training. The step cap always applies.')
    p.add_argument('--resume')
    p.add_argument('--reset-offline-patience', action='store_true',
                   help='After a documented training intervention, reset review patience but retain best score and all training state')
    p.add_argument('--initialize-encoder',help='Warm-start only state encoders, fusion and completion from a checkpoint; fresh U-Net and optimizer')
    p.add_argument('--evaluate-at-end', action='store_true',
                   help='Queue one full physical evaluation at the end of this chosen training burst')
    p.add_argument('--evaluation-reason', default='',
                   help='Evidence motivating this evaluation, recorded with its immutable plan')
    p.add_argument('--evaluation-round-start', type=int,
                   help='Continue the shared work rotation across model runs; cannot go backwards')
    p.add_argument('--allow-world-size-change', action='store_true',
                   help='Keep weights and optimizer; explicitly reseed streams when changing GPU count')
    p.add_argument('--extend-prediction-horizon', action='store_true',
                   help='Explicitly double the action horizon (up to 64) while preserving U-Net weights and optimizer')
    p.add_argument('--extend-observation-history',action='store_true',
                   help='Explicit zero-effect expansion to older causal observations; preserve Adam/EMA and recent-history weights')
    p.add_argument('--add-goal-progress-conditioning',action='store_true',
                   help='Append zero-effect geometric feedback branch, preserving all existing weights and Adam state')
    p.add_argument('--add-command-motion-conditioning',action='store_true',
                   help='Append zero-effect causal command-rate encoder without resetting existing parameters or Adam')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if args.train_seconds is not None and args.train_seconds <= 0:
        p.error('--train-seconds must be positive')
    if args.resume and args.initialize_encoder:
        p.error('Choose resume or encoder initialization, not both')
    if args.reset_offline_patience and not args.resume:
        p.error('Offline patience reset requires --resume')
    if args.extend_prediction_horizon and not args.resume:
        p.error('Horizon extension requires a saved shared policy')
    if args.extend_observation_history and not args.resume:
        p.error('History extension requires a saved shared policy')
    if args.add_goal_progress_conditioning and (not args.resume or args.extend_observation_history):
        p.error('Progress migration requires resume and cannot be combined with history expansion')
    if args.add_command_motion_conditioning and (not args.resume or args.extend_observation_history or args.add_goal_progress_conditioning):
        p.error('Motion migration requires resume and cannot be combined with other architecture migrations')
    if args.evaluate_at_end and not args.evaluation_reason.strip():
        p.error('--evaluate-at-end requires --evaluation-reason')
    config = json.loads(Path(args.config).read_text())
    world = int(os.environ.get('WORLD_SIZE', '1'))
    time_limit=args.update_seconds if args.update_seconds is not None else args.minimum_update_seconds
    timed_updates=time_limit is not None
    if timed_updates and (
            not np.isfinite(time_limit) or time_limit<=0 or
            args.train_seconds is not None or world!=1 or not config.get('offline_convergence')):
        p.error('Timed updates require a positive finite budget and single-GPU offline monitoring without --train-seconds')
    timing_fields=dict(update_seconds_target=args.update_seconds,
                       minimum_update_seconds=args.minimum_update_seconds,step_cap=args.steps)
    response_cfg=config.get('material_response')
    if response_cfg and args.initialize_encoder:
        p.error('FoldResponse initializes only the material encoder, never an existing policy')
    if (response_cfg or config.get('response_distillation')) and world!=1:
        p.error('Material objectives need the single-process training loop')
    if config.get('offline_convergence') and world!=1:
        raise ValueError('Offline convergence control currently requires the measured single-GPU mainline')
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if world > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group('nccl')
        args.device = f'cuda:{local_rank}'
    if config['batch_size'] % world:
        raise ValueError('Global batch_size must divide evenly across training GPUs')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    phase_lock = None
    phase_error = [None]
    if rank == 0:
        try:
            phase_lock = RunPhaseLock(out, 'training')
            if (out/'latest.pt').exists():
                if not args.resume:
                    raise RuntimeError('Existing mainline requires resume from its latest state')
                require_latest_checkpoint(out, args.resume)
        except Exception as error:
            if phase_lock is not None:
                phase_lock.close()
            phase_error[0] = str(error)
    if world > 1:
        dist.broadcast_object_list(phase_error, src=0)
    if phase_error[0] is not None:
        raise RuntimeError(phase_error[0])
    if phase_lock is not None:
        atexit.register(phase_lock.close)
    if (out/'latest.pt').exists() and not args.resume:
        p.error('Existing training run requires --resume or a new output directory')
    torch.set_num_threads(config.get('cpu_threads', 2))
    torch.manual_seed(config['seed'])
    rng = np.random.default_rng(config['seed'] + rank*100003)
    validation_rng = np.random.default_rng(config['seed']+91)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if config.get('cuda_training_graph'):
            # Autograd warmup and capture must share a non-default stream.
            stream=torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            torch.cuda.set_stream(stream)
        torch.cuda.set_per_process_memory_fraction(.65, device)
        if config.get('tf32'):
            torch.set_float32_matmul_precision('high')
    representation=config.get('action_representation','absolute')
    data = ChunkData(config['cache'], config['observation_steps'], config['prediction_steps'],representation,
                     config.get('start_sampling_probability',0.),config.get('transition_sampling_probability',0.),
                     config.get('onset_sampling_probability',0.),config.get('observation_offsets'))
    model = SharedDiffusion(config, data.index['shapes']).to(device)
    encoder_initialization=None
    if args.initialize_encoder:
        source=torch.load(args.initialize_encoder,map_location='cpu',weights_only=False)
        if source['shapes']!=data.index['shapes'] or source['cache_identity']!=data.index['identity']:
            raise ValueError('Encoder warm-start needs the same observation and dataset schema')
        for name in ('encoders','fusion','completion'):
            prefix=name+'.'
            getattr(model,name).load_state_dict({k[len(prefix):]:v for k,v in source['ema'].items() if k.startswith(prefix)})
        encoder_initialization=dict(checkpoint=str(Path(args.initialize_encoder).resolve()),source_step=source['step'],
            components=['encoders','fusion','completion'],unet='fresh',optimizer='fresh')
    from fold_env.response_training import initialize_response,parameter_groups,ResponseTraining
    if response_cfg and not args.resume:
        encoder_initialization=initialize_response(model,response_cfg,data.index['shapes'])
    optimizer = torch.optim.AdamW(parameter_groups(model,config), lr=config['learning_rate'], weight_decay=config['weight_decay'],
                                 fused=True if config.get('optimizer_fused',False) else None)
    ema = copy.deepcopy(model).eval()
    initial, evaluation_round = 0, 0
    migration = None
    horizon_migration = None
    history_migration = None
    progress_migration = None
    motion_migration = None
    skill_candidates={}
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        if saved['config'].get('material_response')!=response_cfg:
            raise ValueError('Response architecture or encoder origin changed on resume')
        skill_candidates=copy.deepcopy(saved.get('offline_skill_candidates',{}))
        if args.add_command_motion_conditioning:
            from fold_env.command_motion_migration import add_command_motion_conditioning
            saved=add_command_motion_conditioning(saved,config)
        elif saved['config'].get('command_motion_conditioning')!=config.get('command_motion_conditioning'):
            raise ValueError('Command motion changes require explicit migration')
        motion_migration=saved.get('command_motion_migration')
        if args.add_goal_progress_conditioning:
            from fold_env.progress_conditioning_migration import add_progress_conditioning
            saved=add_progress_conditioning(saved,config)
        elif saved['config'].get('goal_progress_conditioning')!=config.get('goal_progress_conditioning'):
            raise ValueError('Progress changes require explicit --add-goal-progress-conditioning migration')
        progress_migration=saved.get('goal_progress_migration')
        from fold_env.observation_history import observation_offsets,extend_history_checkpoint
        if args.extend_observation_history:
            saved=extend_history_checkpoint(saved,config)
        elif observation_offsets(saved['config']['observation_steps'],saved['config'].get('observation_offsets'))!=data.history_offsets:
            raise ValueError('History changes require explicit --extend-observation-history migration')
        history_migration=saved.get('observation_history_migration')
        if saved['cache_identity'] != data.index['identity'] or saved['shapes'] != data.index['shapes']:
            raise ValueError('Resume data/observation schema differs')
        structural = ('observation_steps','encoder_width','condition_width','unet_dims',
                      'control_stride','diffusion_train_steps')
        if any(saved['config'][k] != config[k] for k in structural):
            raise ValueError('Architecture/control changes require explicit weight migration or a fresh run')
        prior_horizon=saved['config']['prediction_steps']
        if prior_horizon!=config['prediction_steps']:
            if (not args.extend_prediction_horizon or config['prediction_steps']!=2*prior_horizon
                    or config['prediction_steps']>64 or config['prediction_steps']%8):
                raise ValueError('Changed prediction horizon requires an explicit doubling up to64')
            horizon_migration=dict(from_steps=prior_horizon,to_steps=config['prediction_steps'],
                at_training_step=saved['step'],weights_and_optimizer_preserved=True,
                observation_history_and_control_stride_unchanged=True,
                scope='Same temporal U-Net parameters; longer supervised action windows, not exact continuation of the old objective')
        elif args.extend_prediction_horizon:
            raise ValueError('Horizon extension requested without a longer horizon')
        else:
            horizon_migration=saved.get('horizon_migration')
        if saved['config'].get('action_representation','absolute')!=representation:
            raise ValueError('Changed action targets require a fresh run')
        if saved['config'].get('wrist_anchor_residual',False)!=config.get('wrist_anchor_residual',False):
            raise ValueError('Changed wrist anchor diffusion semantics require a fresh run')
        if saved['config'].get('prediction_type','epsilon')!=config.get('prediction_type','epsilon'):
            raise ValueError('Changed diffusion target semantics require a fresh run, optionally initializing the encoder')
        encoder_initialization=saved.get('encoder_initialization')
        model.load_state_dict(saved['model']); ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = config['learning_rate']
            group['fused'] = True if config.get('optimizer_fused',False) else None
            if group['fused']:
                # Fused AdamW requires device-local scalar step counters.
                for parameter in group['params']:
                    state = optimizer.state[parameter]
                    if 'step' in state: state['step'] = state['step'].to(device)
        stats = saved['stats']
        initial, evaluation_round = saved['step'], saved['evaluation_round']
        validation_rng.bit_generator.state = saved['validation_rng']
        if saved.get('world_size',1) != world:
            if not args.allow_world_size_change:
                raise ValueError('Exact resume requires the same DDP world size; use --allow-world-size-change for explicit migration')
            migration = dict(from_world_size=saved.get('world_size',1), to_world_size=world,
                             step=initial, weights_and_optimizer_preserved=True,
                             random_streams_reseeded=True, bitwise_continuation=False)
            seed = config['seed'] + initial*1009 + rank*100003 + 17
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
        else:
            rank_rng = saved['rank_rng'][rank] if 'rank_rng' in saved else saved
            rng.bit_generator.state = rank_rng['rng']
            torch.set_rng_state(rank_rng['torch_rng'])
            if device.type == 'cuda' and rank_rng['cuda_rng'] is not None:
                torch.cuda.set_rng_state(rank_rng['cuda_rng'], device)
    else:
        stats_path = Path(config['cache'])/('train_stats.npz' if representation=='absolute'
                                           else f'train_stats_{representation}.npz')
        if rank == 0 and not stats_path.exists():
            np.savez(stats_path, **data.statistics())
        if world > 1: dist.barrier()
        with np.load(stats_path) as archive:
            stats = dict(archive)
        if args.initialize_encoder and any(not np.array_equal(stats[k],source['stats'][k]) for k in ('obs_mean','obs_std')):
            raise ValueError('Encoder normalization differs from source checkpoint')
        torch.manual_seed(config['seed']+rank*100003+17)
    if args.evaluation_round_start is not None:
        if args.evaluation_round_start < evaluation_round:
            p.error('--evaluation-round-start cannot repeat an earlier round')
        evaluation_round = args.evaluation_round_start
    model.set_observation_statistics(stats)
    ema.set_observation_statistics(stats)
    tensor_stats = {k:torch.as_tensor(v, device=device) for k,v in stats.items()}
    auxiliary=ResponseTraining(model,tensor_stats,config,device) if response_cfg or config.get('response_distillation') else None
    origin_augmentation=None
    if config.get('goal_origin_translation'):
        if representation!='absolute':raise ValueError('Passive origin augmentation expects absolute commands')
        from fold_env.coordinate_augmentation import GoalOriginTranslation
        origin_augmentation=GoalOriginTranslation(data.index['shapes'],tensor_stats,config['goal_origin_translation'])
    paper_augmentation=None
    if config.get('held_paper_observation_jitter'):
        from fold_env.diffusion_augmentation import HeldPaperObservationJitter
        paper_augmentation=HeldPaperObservationJitter(data.index['shapes'],tensor_stats,config['held_paper_observation_jitter'])
    paper_velocity_augmentation=None
    if config.get('held_paper_velocity_jitter'):
        from fold_env.diffusion_augmentation import HeldPaperVelocityJitter
        paper_velocity_augmentation=HeldPaperVelocityJitter(data.index['shapes'],tensor_stats,config['held_paper_velocity_jitter'])
    augmentation=None
    held_augmentation=None
    if config.get('held_hand_observation_jitter'):
        if representation!='absolute':
            raise ValueError('Captured observation uncertainty requires absolute future command labels')
        from fold_env.diffusion_augmentation import HeldHandObservationJitter
        held_augmentation=HeldHandObservationJitter(data.index['shapes'],tensor_stats,config['held_hand_observation_jitter'])
    # Keep historical clean/perturbed evaluation exactly comparable when the
    # training sensor model changes. This override never changes inference.
    held_training_augmentation=held_augmentation
    if config.get('training_held_hand_observation_jitter'):
        if representation!='absolute':
            raise ValueError('Captured sensor training requires absolute future command labels')
        from fold_env.diffusion_augmentation import HeldHandObservationJitter
        held_training_augmentation=HeldHandObservationJitter(data.index['shapes'],tensor_stats,
            config['training_held_hand_observation_jitter'])
    if config.get('free_hand_translation_jitter_m',0):
        from fold_env.diffusion_augmentation import FreeHandTranslationJitter
        augmentation=FreeHandTranslationJitter(data.index['shapes'],tensor_stats,
            config['free_hand_translation_jitter_m'],config.get('free_hand_translation_jitter_probability',.5),representation,
            stationary_radius_m=config.get('stationary_free_hand_translation_jitter_m',0.),
            stationary_rotation_degrees=config.get('stationary_free_hand_rotation_jitter_degrees',0.))
    free_training_augmentation=augmentation
    if config.get('training_free_approach_translation'):
        if representation!='absolute':raise ValueError('Smooth approach labels require absolute commands')
        from fold_env.free_approach_augmentation import FreeApproachTranslation
        free_training_augmentation=FreeApproachTranslation(data.index['shapes'],tensor_stats,
            config['training_free_approach_translation'])
    history_augmentation=None
    if config.get('training_history_context_reset'):
        from fold_env.history_context_augmentation import CausalHistoryReset
        history_augmentation=CausalHistoryReset(config['training_history_context_reset'])
        if history_augmentation.keep_recent>=config['observation_steps']:
            raise ValueError('History reset must preserve a proper recent suffix')
    fast_data = DeviceChunkData(data,stats,device) if config.get('preload_gpu',False) and device.type=='cuda' else None
    onset_panel=None
    onset_baseline=None
    if config.get('offline_joint_onset_review',False):
        if fast_data is None:raise ValueError('Joint-onset review currently requires the preloaded training cache')
        from fold_env.onset_training_review import FrozenOnsetPanel
        onset_panel=FrozenOnsetPanel(data,fast_data)
        if config.get('offline_onset_regression_baseline'):
            onset_baseline=json.loads(Path(config['offline_onset_regression_baseline']).read_text())
    controls = [_native_control(e['physics_contract'], config['control_stride']) for e in data.index['episodes']]
    if any(c != controls[0] for c in controls):
        raise ValueError('Mixed physical control units')
    if config.get('command_motion_conditioning') and not np.isclose(
            config['command_motion_conditioning']['control_period_s'],controls[0]['dt']*config['control_stride']):
        raise ValueError('Command motion rates use a different physical sample period')
    upstream_dir = ROOT/'third_party/diffusion_policy'
    revision = upstream_dir/'UPSTREAM_COMMIT'
    upstream = (revision.read_text().strip() if revision.is_file() else
                subprocess.check_output(['git','-C',str(upstream_dir),'rev-parse','HEAD'],text=True).strip())
    if rank == 0: (out/'run.json').write_text(json.dumps(dict(config=config,cache_identity=data.index['identity'],
        upstream_diffusion_policy_commit=upstream,train_works=sorted(data.groups['train']),
        horizon_migration=horizon_migration,
        observation_history_migration=history_migration,
        goal_progress_migration=progress_migration,
        command_motion_migration=motion_migration,
        valid_works=sorted(data.groups['valid']),resume=args.resume,device=str(device),world_size=world,
        world_size_migration=migration,
        encoder_initialization=encoder_initialization,
        evaluation_policy=dict(periodic_steps=config.get('evaluation_every',0),
            evaluate_at_end=args.evaluate_at_end,reason=args.evaluation_reason,
            next_round=evaluation_round,training_seconds=args.train_seconds,**timing_fields),
        global_batch_size=config['batch_size'],
        physical_evaluation='queued separately; supervised metrics are not task success'),indent=2)+'\n')
    network = DistributedDataParallel(model,device_ids=[local_rank]) if world > 1 else model
    monitor=None
    if config.get('offline_convergence'):
        from fold_env.offline_training_review import PlateauReview
        prior=saved.get('offline_training_review') if args.resume else None
        monitor=PlateauReview(config['offline_convergence'],config['learning_rate'],prior)
        if args.reset_offline_patience:
            if not args.resume or not config.get('offline_intervention'):
                raise ValueError('Patience reset requires resume and a documented offline_intervention')
            monitor.state.update(bad_reviews=0,reductions=0,learning_rate=config['learning_rate'],plateau_best_score=None)
        config['learning_rate']=monitor.state['learning_rate']
        for group in optimizer.param_groups:group['lr']=config['learning_rate']
    update_seconds=float(saved.get('update_seconds',0.)) if args.resume else 0.
    if args.update_seconds is not None and update_seconds>=args.update_seconds:
        p.error('The checkpoint has already reached this update time budget')
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s,f: stop.append(s))
    def batch(split, generator, batch_size=None):
        count = config['batch_size']//world if batch_size is None else batch_size
        if fast_data is not None:
            return fast_data.sample(count,split)
        obs, action, done, works = data.sample(generator, count, split)
        obs = torch.as_tensor(obs, device=device)
        action = torch.as_tensor(action, device=device)
        obs = ((obs-tensor_stats['obs_mean'])/tensor_stats['obs_std']).clamp(-10,10)
        action = (action-tensor_stats['action_mean'])/tensor_stats['action_scale']
        return obs, action, torch.as_tensor(done, device=device), works
    def save(step, name):
        rank_state=dict(rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
        states=[None]*world
        if world > 1: dist.all_gather_object(states,rank_state)
        else: states=[rank_state]
        if rank != 0: return out/name
        value = dict(architecture='shared_diffusion_unet_v1', config=config, shapes=data.index['shapes'],
            model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),stats=stats,
            step=step,evaluation_round=evaluation_round,cache_identity=data.index['identity'],
            control_contract=controls[0],rng=rng.bit_generator.state,
            validation_rng=validation_rng.bit_generator.state,torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,rank_rng=states,world_size=world,
            upstream_diffusion_policy_commit=upstream,world_size_migration=migration)
        value['encoder_initialization']=encoder_initialization
        value['horizon_migration']=horizon_migration
        value['observation_history_migration']=history_migration
        value['goal_progress_migration']=progress_migration
        value['command_motion_migration']=motion_migration
        value['offline_skill_candidates']=copy.deepcopy(skill_candidates)
        value['offline_training_review']=copy.deepcopy(monitor.state) if monitor else None
        if timed_updates:
            value.update(update_seconds=update_seconds,**timing_fields)
        atomic_save(value,out/name)
        return out/name
    def offline_review(step,elapsed):
        nonlocal skill_candidates
        from fold_env.offline_training_review import (action_errors,summarize_errors,
            hand_transition_counts,summarize_transition_counts)
        ema.eval();values=[];robustness_values=[];components=[];high_noise_values=[];paper_robustness_values=[]
        velocity_robustness_values=[]
        origin_robustness_values=[]
        devices=[device.index or 0] if device.type=='cuda' else []
        with torch.no_grad(),torch.random.fork_rng(devices=devices),data.fixed_forecast_sampling():
            torch.manual_seed(983172);fixed_rng=np.random.default_rng(983172)
            for vi in range(16):
                x,y,d,_=batch('valid',fixed_rng,128)
                v,parts=ema.loss(x,y,d,tensor_stats['action_active']);values.append(float(v))
                components.append({k:float(value) for k,value in parts.items()})
                if config['offline_convergence'].get('monitor_high_noise',False):
                    with torch.random.fork_rng(devices=devices):
                        torch.manual_seed(817311+vi)
                        _,high=ema.loss(x,y,d,tensor_stats['action_active'],diagnostic_timestep=config['diffusion_train_steps']-1)
                        high_noise_values.append(float(high['diffusion']))
                if held_augmentation is not None:
                    with torch.random.fork_rng(devices=devices):
                        torch.manual_seed(713901+vi)
                        nx,ny=held_augmentation(x,y)
                        v,_=ema.loss(nx,ny,d,tensor_stats['action_active']);robustness_values.append(float(v))
                if paper_augmentation is not None:
                    with torch.random.fork_rng(devices=devices):
                        torch.manual_seed(881671+vi)
                        nx,ny=paper_augmentation(x,y)
                        v,_=ema.loss(nx,ny,d,tensor_stats['action_active']);paper_robustness_values.append(float(v))
                if paper_velocity_augmentation is not None:
                    with torch.random.fork_rng(devices=devices):
                        torch.manual_seed(771513+vi)
                        nx,ny=paper_velocity_augmentation(x,y)
                        v,_=ema.loss(nx,ny,d,tensor_stats['action_active']);velocity_robustness_values.append(float(v))
                if origin_augmentation is not None:
                    with torch.random.fork_rng(devices=devices):
                        torch.manual_seed(661352+vi)
                        nx,ny=origin_augmentation(x,y)
                        v,_=ema.loss(nx,ny,d,tensor_stats['action_active']);origin_robustness_values.append(float(v))
            forecasts={};transitions={}
            for split,count in [('train',4),('valid',2)]:
                torch.manual_seed(421903 if split=='train' else 421904)
                fixed_rng=np.random.default_rng(421903 if split=='train' else 421904)
                generator=torch.Generator(device=device).manual_seed(577321)
                parts=[];noisy_parts=[];labels=[];transition_parts=[]
                for vi in range(count):
                    x,y,d,works=batch(split,fixed_rng,128);labels.extend(works)
                    generator_state=generator.get_state()
                    prediction,_=ema.predict(x,generator,action_active=tensor_stats['action_active'])
                    parts.append(action_errors(prediction,y,tensor_stats,config['execute_steps']))
                    transition_parts.append(hand_transition_counts(prediction,y,tensor_stats))
                    if split in ('train','valid'):
                        with torch.random.fork_rng(devices=devices):
                            torch.manual_seed(992431+vi);nx,ny=x,y
                            if augmentation is not None:nx,ny=augmentation(nx,ny)
                            if held_augmentation is not None:nx,ny=held_augmentation(nx,ny)
                            if paper_augmentation is not None:nx,ny=paper_augmentation(nx,ny)
                            if paper_velocity_augmentation is not None:nx,ny=paper_velocity_augmentation(nx,ny)
                            if origin_augmentation is not None:nx,ny=origin_augmentation(nx,ny)
                            generator.set_state(generator_state)
                            prediction,_=ema.predict(nx,generator,action_active=tensor_stats['action_active'])
                            noisy_parts.append(action_errors(prediction,ny,tensor_stats,config['execute_steps']))
                forecasts[split]=summarize_errors(parts,labels)
                transitions[split]=summarize_transition_counts(transition_parts,labels)
                if noisy_parts:forecasts[split+'_synthetic_perturbation']=summarize_errors(noisy_parts,labels)
            if set(forecasts['train']['per_work'])!=set(data.groups['train']):
                raise RuntimeError('Fixed offline diagnostic did not cover all training works')
            onset_forecast=onset_panel.evaluate(ema,tensor_stats,config['execute_steps']) if onset_panel else None
        clean=float(np.mean(values));robust=float(np.mean(robustness_values)) if robustness_values else clean
        record=dict(step=step,validation_loss=clean,validation_windows=2048,validation_seed=983172,
            validation_components={k:float(np.mean([v[k] for v in components])) for k in components[0]},
            captured_observation_robustness_loss=robust,forecast=forecasts,hand_transitions=transitions,
            selection_score=(clean+robust)/2,training_elapsed_seconds=elapsed,
            interpretation='Offline fit and synthetic observation robustness only. Validation robot labels cover3seen works; unseen-work success and physical skill remain unproven.')
        high_noise_score=float(np.mean(high_noise_values)) if high_noise_values else None
        if onset_forecast is not None:record['joint_motion_onsets']=onset_forecast
        if onset_forecast is not None and onset_baseline is not None:
            checks={}
            for split in ('train','valid'):
                old=onset_baseline['splits'][split]['first_release_per_operation']['transitions']['overall']
                new=onset_forecast['splits'][split]['first_release_per_operation']['transitions']['overall']
                expected=old['observed_release_target_hands'];minimum=old['observed_release_end_open_hands']
                actual=new['observed_release_end_open_hands']
                checks[split]=dict(expected_hands=expected,minimum_open=minimum,actual_open=actual,
                    passed=new['observed_release_target_hands']==expected and actual>=minimum)
                old_grasp=onset_baseline['splits'][split]['grasp_onset']['transitions']['overall']
                new_grasp=onset_forecast['splits'][split]['grasp_onset']['transitions']['overall']
                if 'observed_grasp_target_hands' in old_grasp:
                    checks[split]['expected_grasp_hands']=old_grasp['observed_grasp_target_hands']
                    checks[split]['minimum_closed']=old_grasp['observed_grasp_end_closed_hands']
                    checks[split]['actual_closed']=new_grasp['observed_grasp_end_closed_hands']
                    checks[split]['passed']&=(new_grasp['observed_grasp_target_hands']==old_grasp['observed_grasp_target_hands']
                        and new_grasp['observed_grasp_end_closed_hands']>=old_grasp['observed_grasp_end_closed_hands'])
            record['onset_regression']=dict(baseline_step=onset_baseline['step'],checks=checks,
                passed=all(v['passed'] for v in checks.values()),
                scope='Preserve already demonstrated offline first-release opening; not physical acceptance.')
        if paper_robustness_values:
            record['paper_observation_robustness_loss']=float(np.mean(paper_robustness_values))
            record['paper_uncertainty_scope']=config['held_paper_observation_jitter']
        if velocity_robustness_values:
            record['paper_velocity_robustness_loss']=float(np.mean(velocity_robustness_values))
            record['paper_velocity_uncertainty_scope']=config['held_paper_velocity_jitter']
        if origin_robustness_values:
            record['goal_origin_robustness_loss']=float(np.mean(origin_robustness_values))
            record['goal_origin_scope']=config['goal_origin_translation']
        if paper_robustness_values or velocity_robustness_values:
            record['selection_scope']='Clean and original held-hand losses unchanged; paper position/velocity robustness are additional diagnostics, excluded from the historical selection score.'
        if high_noise_score is not None:record['high_noise_validation_diffusion_loss']=high_noise_score
        previous_high_best=monitor.state.get('progress_best_step')
        decision,improved=monitor.observe(step,record['selection_score'],elapsed,progress_score=high_noise_score)
        from fold_env.offline_skill_candidates import guard_review_decision
        decision=guard_review_decision(decision,record)
        if decision=='offline_plateau_review_required' and config.get('fixed_step_budget'):
            decision='continue_to_step_budget'
        if timed_updates:
            record.update(update_seconds=update_seconds,**timing_fields)
        if (decision=='offline_plateau_review_required' and args.minimum_update_seconds is not None
                and update_seconds<args.minimum_update_seconds):
            decision='continue_to_minimum_update_time'
        config['learning_rate']=monitor.state['learning_rate']
        for group in optimizer.param_groups:group['lr']=config['learning_rate']
        record.update(decision=decision,improved=improved,learning_rate=config['learning_rate'],monitor=copy.deepcopy(monitor.state))
        from fold_env.offline_skill_candidates import select_skill_candidates
        skill_candidates,promoted=select_skill_candidates(record,skill_candidates)
        record['offline_skill_candidate_promotions']=promoted
        if config.get('archive_validations') and step > initial and decision!='nonfinite_review':
            from fold_env.validation_archive import archive_review
            archive_review(out, record, save, bool(config.get('response_distillation')))
        for name in promoted:save(step,skill_candidates[name]['checkpoint'])
        if skill_candidates:(out/'offline_skill_candidates.json').write_text(json.dumps(skill_candidates,indent=2)+'\n')
        with (out/'offline_reviews.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        if improved:save(step,'best_offline.pt')
        if high_noise_score is not None and monitor.state.get('progress_best_step')!=previous_high_best:
            save(step,'best_high_noise.pt')
        (out/'offline_training_status.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(dict(offline_review=step,validation_loss=clean,selection_score=record['selection_score'],decision=decision,learning_rate=config['learning_rate'])),flush=True)
        return record
    graphs=None
    if config.get('cuda_training_graph'):
        if world!=1 or device.type!='cuda':
            raise ValueError('Training graphs require single GPU')
        from fold_env.training_graph import TrainingGraph
        graphs=TrainingGraph(model)
        was_frozen=False

    def augment(obs,actions):
        if free_training_augmentation is not None:
            obs,actions=free_training_augmentation(obs,actions)
        if held_training_augmentation is not None:
            obs,actions=held_training_augmentation(obs,actions)
        if paper_augmentation is not None:
            obs,actions=paper_augmentation(obs,actions)
        if paper_velocity_augmentation is not None:
            obs,actions=paper_velocity_augmentation(obs,actions)
        if origin_augmentation is not None:
            obs,actions=origin_augmentation(obs,actions)
        if history_augmentation is not None:
            obs,actions=history_augmentation(obs,actions)
        return obs,actions

    if config.get('cuda_augmentation_graph'):
        if not graphs:
            raise ValueError('Augmentation replay requires the single-stream training graph')
        from fold_env.training_graph import AugmentationGraph
        augment=AugmentationGraph(augment)

    def objective(obs,actions,done,*features):
        if features:
            loss,components=model.loss(obs,actions,done,tensor_stats['action_active'],prepared=features)
        else:
            loss, components = network(obs,actions,done,tensor_stats['action_active'])
        if auxiliary:
            loss=auxiliary.auxiliary(model,step,loss,components)
        return loss,components

    offline_stop=None
    prior_training_seconds=monitor.state['training_seconds'] if monitor else 0.
    if monitor and (monitor.state['best_score'] is None or args.reset_offline_patience):
        offline_review(initial,prior_training_seconds)
    start = time.monotonic()
    coverage = {w:0 for w in data.groups['train']}
    step = initial
    time_budget_reached = False
    with (out/'metrics.jsonl' if rank==0 else Path('/dev/null')).open('a',buffering=1) as log:
        for step in range(initial+1,args.steps+1):
            if timed_updates:
                update_start=time.monotonic()
            model.train()
            if auxiliary:
                auxiliary.schedule(model,optimizer,step)
            obs, actions, done, works = batch('train',rng)
            for work in works: coverage[work] += 1
            obs,actions=augment(obs,actions)
            if graphs:
                metric=bool(response_cfg and response_cfg['metric_weight'] and step>response_cfg['freeze_steps']
                            and step%response_cfg['metric_interval']==0)
                dc=config.get('response_distillation')
                correcting=bool(dc and step%dc['interval']==0)
                key=(bool(response_cfg and step<=response_cfg['freeze_steps']),metric,correcting)
                if not key[0] and was_frozen:
                    graphs=TrainingGraph(model)
                was_frozen=key[0]
                if correcting:
                    optimizer.zero_grad(set_to_none=True)
                    loss,components=objective(obs,actions,done)
                    loss.backward()
                else:
                    features=(model.progress_features(obs),model.motion_features(obs))
                    loss,components=graphs.run(key,objective,obs,actions,done,*features)
            else:
                loss,components=objective(obs,actions,done)
            finite=torch.isfinite(loss).int()
            if world>1:dist.all_reduce(finite,op=dist.ReduceOp.MIN)
            if not finite:
                save(step-1,'nonfinite_last_finite.pt')
                raise RuntimeError('Nonfinite loss; saved last finite weights')
            if not graphs:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            finite=torch.isfinite(grad).int()
            if world>1:dist.all_reduce(finite,op=dist.ReduceOp.MIN)
            if not finite:
                raise RuntimeError('Nonfinite gradients; optimizer step not executed')
            optimizer.step()
            decay = min(config['ema_decay'],1-(step+1)**(-.75))
            with torch.no_grad():
                if config.get('ema_foreach',False):
                    torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),1-decay)
                else:
                    for target, source in zip(ema.parameters(),model.parameters()):
                        target.lerp_(source,1-decay)
            if timed_updates:
                if device.type=='cuda' and (step%25==0 or step==initial+1):
                    torch.cuda.synchronize(device)
                update_seconds+=time.monotonic()-update_start
                time_budget_reached=args.update_seconds is not None and update_seconds>=args.update_seconds
            if rank == 0 and (step % 25 == 0 or step == initial+1):
                record = dict(step=step,loss=float(loss),**{k:float(v) for k,v in components.items()},
                    gradient_norm=float(grad),elapsed_seconds=time.monotonic()-start,
                    learning_rate=optimizer.param_groups[0]['lr'],
                    steps_per_second=(step-initial)/max(time.monotonic()-start,1e-6),
                    global_windows_per_second=(step-initial)*config['batch_size']/max(time.monotonic()-start,1e-6),
                    sampled_works=coverage,completion_fraction=float(done.mean()))
                if timed_updates:
                    record.update(update_seconds=update_seconds,**timing_fields)
                log.write(json.dumps(record)+'\n')
                (out/'status.json').write_text(json.dumps(dict(status='training',**record),indent=2)+'\n')
                print(json.dumps({k:v for k,v in record.items() if k!='sampled_works'}),flush=True)
            if monitor and (step % config['validation_every'] == 0 or time_budget_reached or
                            step in config.get('additional_validation_steps',()) or
                            ((timed_updates or config.get('archive_validations')) and step==args.steps)):
                review=offline_review(step,prior_training_seconds+time.monotonic()-start)
                log.write(json.dumps({k:v for k,v in review.items() if k!='forecast'})+'\n')
                if review['decision'] in ('nonfinite_review','offline_plateau_review_required',
                                           'offline_skill_regression_review_required'):
                    offline_stop=review['decision']
            if monitor is None and rank == 0 and step % config['validation_every'] == 0:
                ema.eval()
                values=[];robustness_values=[]
                # Isolate validation random draws from the training noise stream.
                devices=[device.index or 0] if device.type=='cuda' else []
                with torch.no_grad(), torch.random.fork_rng(devices=devices):
                    # Fixed examples/noise/count across batch sizes, checkpoints and GPU counts.
                    torch.manual_seed(983172)
                    fixed_validation_rng = np.random.default_rng(983172)
                    for validation_batch in range(16):
                        x,y,d,_=batch('valid',fixed_validation_rng,128)
                        v,_=ema.loss(x,y,d,tensor_stats['action_active']);values.append(float(v))
                        if held_augmentation is not None:
                            # The extra diagnostic must not alter the existing
                            # clean validation examples or diffusion noise.
                            with torch.random.fork_rng(devices=devices):
                                torch.manual_seed(713901+validation_batch)
                                noisy_x,noisy_y=held_augmentation(x,y)
                                v,_=ema.loss(noisy_x,noisy_y,d,tensor_stats['action_active'])
                                robustness_values.append(float(v))
                log.write(json.dumps(dict(step=step,validation_loss=float(np.mean(values)),
                    validation_windows=2048,validation_seed=983172,
                    captured_observation_robustness_loss=(float(np.mean(robustness_values)) if robustness_values else None),
                    robustness_scope='Synthetic observation uncertainty only; not physical rollout success',
                    interpretation='Supervised loss only; requires physical closed-loop evaluation'))+'\n')
            if args.update_seconds is None:
                time_budget_reached = bool(args.train_seconds is not None and
                    time.monotonic()-start >= args.train_seconds)
            if world > 1:
                timed_out=torch.tensor(int(time_budget_reached),device=device)
                dist.all_reduce(timed_out,op=dist.ReduceOp.MAX)
                time_budget_reached=bool(timed_out)
            periodic = config.get('evaluation_every',0)
            if not stop and ((periodic and step % periodic == 0) or
                    (args.evaluate_at_end and (step == args.steps or time_budget_reached))):
                checkpoint=out/f'step_{step:07d}.pt'
                # Persist the next round number in the checkpoint for exact resume.
                this_round=evaluation_round; evaluation_round+=1
                save(step,checkpoint.name)
                if rank == 0:
                    plan=write_plan(out/'evaluations',config,data.index['train_works'],this_round,checkpoint,
                                    reason=args.evaluation_reason or 'Periodic evaluation')
                    print(json.dumps(dict(physical_evaluation_queued=str(plan))),flush=True)
            if step % config['checkpoint_every'] == 0:
                save(step,'latest.pt')
            stopping=bool(stop) or (out/'pause.request').exists()
            if world>1:
                stopping_tensor=torch.tensor(int(stopping),device=device)
                dist.all_reduce(stopping_tensor,op=dist.ReduceOp.MAX)
                stopping=bool(stopping_tensor)
            if stopping or time_budget_reached or offline_stop:
                break
    if monitor:monitor.state['training_seconds']=prior_training_seconds+time.monotonic()-start
    save(step,'latest.pt')
    if rank == 0:
        final_status=dict(step=step,signals=stop,
        status='stopped_by_signal' if stop else ('paused_by_request' if (out/'pause.request').exists()
            else offline_stop or ('time_budget_complete' if time_budget_reached else 'step_budget_complete')),
        training_loop_seconds=time.monotonic()-start,
        goal_complete=False)
        if timed_updates:
            final_status.update(update_seconds=update_seconds,**timing_fields)
        (out/'training_exit.json').write_text(json.dumps(final_status,indent=2)+'\n')
        (out/'status.json').write_text(json.dumps(final_status,indent=2)+'\n')
    if world > 1: dist.destroy_process_group()


if __name__ == '__main__':
    main()
