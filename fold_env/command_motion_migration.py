"""Append motion conditioning without resetting any shared-policy state."""
import copy
import torch


def add_command_motion_conditioning(saved,config):
    from fold_env.shared_diffusion import SharedDiffusion
    previous=saved['config']
    if previous.get('command_motion_conditioning') or not config.get('command_motion_conditioning'):
        raise ValueError('Motion conditioning must be added exactly once')
    keys=('observation_steps','observation_offsets','encoder_width','condition_width','unet_dims',
        'prediction_steps','control_stride','diffusion_train_steps','action_representation',
        'prediction_type','wrist_anchor_residual','goal_residual_conditioning','goal_progress_conditioning')
    if any(previous.get(k)!=config.get(k) for k in keys):raise ValueError('Unrelated architecture change')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(26012027)
        before=SharedDiffusion(previous,saved['shapes']);after=SharedDiffusion(config,saved['shapes'])
    old=[n for n,_ in before.named_parameters()];new=[n for n,_ in after.named_parameters()]
    if new[:len(old)]!=old or not all(n.startswith('command_motion_') for n in new[len(old):]):
        raise ValueError('Motion parameters must be appended')
    result=dict(saved,config=dict(config))
    for kind in ('model','ema'):
        weights=dict(saved[kind])
        for key,value in after.state_dict().items():
            if key not in weights:weights[key]=value.clone()
        after.load_state_dict(weights,strict=True);result[kind]=weights
    optimizer=copy.deepcopy(saved['optimizer'])
    if len(optimizer['param_groups'])!=1 or optimizer['param_groups'][0]['params']!=list(range(len(old))):
        raise ValueError('Unsupported Adam parameter layout')
    optimizer['param_groups'][0]['params']=list(range(len(new)))
    result['optimizer']=optimizer
    result['command_motion_migration']=dict(source_step=saved['step'],old_parameter_objects=len(old),
        appended_parameters=new[len(old):],initial_predictions='unchanged: zero output projection',
        preserved='all prior model/EMA weights, Adam moments and step counters, data and labels',
        features='observed past/current command rates only; prediction stays learned, no extrapolation override')
    return result
