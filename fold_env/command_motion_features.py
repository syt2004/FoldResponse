"""Causal command secant rates; no future commands, teacher phase or task ID."""
import torch


def command_motion_features(commands, offsets, control_period_s, translation_scale_m_s=.15,
                            rotation_matrix_scale_s=1., joint_scale_rad_s=1.):
    """Return B x ((history-1)*68) translation/matrix/joint finite differences.

    Matrix secants are not claimed to be angular velocities for large turns.
    All older observations compare with the current command, using their actual
    sampling intervals. Repeated boundary observations naturally give zero.
    """
    if commands.ndim!=3 or commands.shape[-1]!=76 or len(offsets)!=commands.shape[1]:
        raise ValueError('Expected paired causal history and dual-hand command layout')
    if len(offsets)<2 or offsets[-1]!=0 or any(a>=b for a,b in zip(offsets,offsets[1:])):
        raise ValueError('Strictly increasing past offsets ending at zero required')
    if min(control_period_s,translation_scale_m_s,rotation_matrix_scale_s,joint_scale_rad_s)<=0:
        raise ValueError('Positive motion units required')
    interval=commands.new_tensor([-v*control_period_s for v in offsets[:-1]])
    rates=(commands[:,-1:]-commands[:,:-1])/interval[None,:,None]
    xyz=[3,7,11,41,45,49]
    rotations=[s+i*4+j for s in (0,38) for i in range(3) for j in range(3)]
    joints=list(range(16,38))+list(range(54,76))
    features=torch.cat([rates[...,xyz]/translation_scale_m_s,
        rates[...,rotations]/rotation_matrix_scale_s,rates[...,joints]/joint_scale_rad_s],-1)
    return features.clamp(-10,10).flatten(1)
