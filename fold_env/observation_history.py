"""Causal sparse histories and explicit zero-effect continuation of their encoder."""
import copy


def observation_offsets(steps, offsets=None):
    values=tuple(range(1-steps,1)) if offsets is None else tuple(offsets)
    if (len(values)!=steps or not values or any(type(v) is not int for v in values)
            or values[-1]!=0 or any(a>=b for a,b in zip(values,values[1:]))):
        raise ValueError('History offsets must be strictly increasing integer past ticks ending at zero')
    return values


def extend_history_checkpoint(saved,config):
    """Append older observations; retain old weights, EMA and every Adam moment."""
    import torch
    from fold_env.shared_diffusion import SharedDiffusion
    previous=saved['config']
    old=observation_offsets(previous['observation_steps'],previous.get('observation_offsets'))
    new=observation_offsets(config['observation_steps'],config.get('observation_offsets'))
    if len(new)<=len(old) or new[-len(old):]!=old:
        raise ValueError('History expansion must preserve the entire previous recent history')
    for key in ('encoder_width','condition_width','unet_dims','prediction_steps','control_stride',
                'diffusion_train_steps','action_representation','prediction_type','wrist_anchor_residual'):
        if previous.get(key)!=config.get(key):raise ValueError('Unrelated architecture change: '+key)
    if (previous.get('goal_residual_conditioning') or config.get('goal_residual_conditioning')
            or previous.get('goal_progress_conditioning') or config.get('goal_progress_conditioning')):
        raise ValueError('Residual-branch history expansion requires a separate explicit migration')
    if previous.get('command_motion_conditioning') or config.get('command_motion_conditioning'):
        raise ValueError('Command-rate history expansion requires explicit branch migration')
    before=SharedDiffusion(previous,saved['shapes']);after=SharedDiffusion(config,saved['shapes'])
    names=[n for n,_ in before.named_parameters()]
    if names!=[n for n,_ in after.named_parameters()]:raise ValueError('Parameter order changed')
    key='fusion.0.weight';expected=after.state_dict()[key].shape
    old_shape=saved['model'][key].shape
    def pad(value):
        if value.shape!=old_shape:raise ValueError('Unexpected fusion/moment shape')
        result=value.new_zeros(expected);result[:,-old_shape[1]:]=value;return result
    result=dict(saved,config=dict(config))
    for kind in ('model','ema'):
        weights=dict(saved[kind]);weights[key]=pad(weights[key])
        after.load_state_dict(weights,strict=True);result[kind]=weights
    optimizer=copy.deepcopy(saved['optimizer'])
    if len(optimizer['param_groups'])!=1 or optimizer['param_groups'][0]['params']!=list(range(len(names))):
        raise ValueError('Unsupported optimizer parameter layout')
    index=names.index(key)
    for name in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
        if name in optimizer['state'].get(index,{}):
            optimizer['state'][index][name]=pad(optimizer['state'][index][name])
    result['optimizer']=optimizer
    result['observation_history_migration']=dict(source_step=saved['step'],from_offsets=list(old),
        to_offsets=list(new),changed_parameter=key,existing_weights_and_moments='preserved exactly',
        older_history_weights_and_moments='zero initialized; existing shared Adam step counter retained',
        dataset_and_action_targets='unchanged',source='current latest checkpoint')
    return result
