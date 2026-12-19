"""Explicit append-only migration; preserve the shared policy and Adam state."""
import copy
import torch


def add_progress_conditioning(saved, config):
    from fold_env.shared_diffusion import SharedDiffusion
    old=saved['config']
    if old.get('goal_progress_conditioning') or not config.get('goal_progress_conditioning'):
        raise ValueError('Progress migration must add the branch exactly once')
    protected=('observation_steps','observation_offsets','encoder_width','condition_width',
        'unet_dims','prediction_steps','control_stride','diffusion_train_steps',
        'action_representation','prediction_type','wrist_anchor_residual','goal_residual_conditioning')
    if any(old.get(k)!=config.get(k) for k in protected):
        raise ValueError('Unrelated architecture change during progress migration')
    # Building the new branch must not perturb the continuation RNG stream.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(26012026)
        before=SharedDiffusion(old,saved['shapes']);after=SharedDiffusion(config,saved['shapes'])
    previous=[n for n,_ in before.named_parameters()]
    current=[n for n,_ in after.named_parameters()]
    if current[:len(previous)]!=previous or not all(n.startswith('goal_progress_') for n in current[len(previous):]):
        raise ValueError('Progress parameters must be appended')
    result=dict(saved,config=dict(config))
    added=after.state_dict()
    for kind in ('model','ema'):
        weights=dict(saved[kind])
        for key,value in added.items():
            if key not in weights:weights[key]=value.clone()
        after.load_state_dict(weights,strict=True)
        result[kind]=weights
    optimizer=copy.deepcopy(saved['optimizer'])
    if len(optimizer['param_groups'])!=1 or optimizer['param_groups'][0]['params']!=list(range(len(previous))):
        raise ValueError('Unsupported optimizer layout')
    optimizer['param_groups'][0]['params']=list(range(len(current)))
    result['optimizer']=optimizer
    result['goal_progress_migration']=dict(source_step=saved['step'],
        previous_parameter_objects=len(previous),new_parameters=current[len(previous):],
        initialization='zero projection: unchanged predictions before continuation',
        preserved='all existing model/EMA weights, Adam moments and step counters; cache and labels unchanged',
        feature_scope='causal paper, velocity and material goal only; no teacher phase or task identity')
    return result
