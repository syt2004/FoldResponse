"""Common learned-command velocity envelope, independent of origami work."""
import numpy as np


def with_joint_speed_limit(limits, override=None):
    """Explicit decoder-only override; keep wrist limits and smoothing fixed."""
    if override is None:
        return None if limits is None else dict(limits)
    if (limits is None or isinstance(override, bool) or
            not np.isfinite(override) or not 0 < override <= 3.):
        raise ValueError('Joint speed override must be positive and at most3rad/s')
    return dict(limits, joint_rad_s=float(override))


def bounded_policy_action(action, previous, scale, dt, limits):
    action=np.asarray(action,dtype=np.float64);previous=np.asarray(previous,dtype=np.float64)
    scale=np.asarray(scale,dtype=np.float64)
    if action.shape!=(56,) or previous.shape!=(56,) or scale.shape!=(56,):
        raise ValueError('Expected the common 56-D bimanual interface')
    if not np.isfinite(action).all() or not np.isfinite(previous).all() or np.any(scale<=0) or dt<=0:
        raise ValueError('Invalid action/controller units')
    caps=[limits[k] for k in ('wrist_m_s','rotation_rad_s','joint_rad_s')]
    if min(caps)<=0 or limits['smoothing_seconds']<0:
        raise ValueError('Invalid shared motion limits')
    velocity=action*scale;factor=max(1.,float(abs(action).max()))
    for start in (0,28):
        factor=max(factor,float(np.linalg.norm(velocity[start:start+3])/caps[0]),
                   float(np.linalg.norm(velocity[start+3:start+6])/caps[1]),
                   float(np.max(np.abs(velocity[start+6:start+28]))/caps[2]))
    bounded=action/factor
    alpha=1. if limits['smoothing_seconds']==0 else -np.expm1(-dt/limits['smoothing_seconds'])
    return previous+alpha*(bounded-previous)
