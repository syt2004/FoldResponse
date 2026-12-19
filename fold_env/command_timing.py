"""Bounded common time for a learned bimanual waypoint, without changing it.

This is an execution-only clock. Observation sampling must stay on real control
ticks. A clipped duration requires replanning, never treating an unreached target
as reached. No reference trajectory or task identifier enters this calculation.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def waypoint_duration(current, target, action_scale, dt, stride, limits, config):
    if config.get('version') != 'bounded_bimanual_waypoint_time_v1':
        raise ValueError('Unknown waypoint clock')
    current=np.asarray(current);target=np.asarray(target);scale=np.asarray(action_scale)
    if (current.shape!=(76,) or target.shape!=(76,) or scale.shape!=(56,) or
            not np.isfinite(np.r_[current,target,scale]).all() or np.any(scale<=0) or
            not np.isfinite(dt) or dt<=0 or type(stride) is not int or stride<=0):
        raise ValueError('Invalid waypoint or physical control contract')
    maximum=float(config['maximum_waypoint_seconds'])
    if not np.isfinite(maximum) or maximum<stride*dt:
        raise ValueError('Waypoint time budget must cover one real control period')
    required=stride*dt
    for side in (0,1):
        k=side*38;old=current[k:k+16].reshape(4,4);new=target[k:k+16].reshape(4,4)
        u,_,vh=np.linalg.svd(new[:3,:3])
        rotation=u@np.diag([1.,1.,np.linalg.det(u@vh)])@vh
        displacement=new[:3,3]-old[:3,3]
        spin=Rotation.from_matrix(rotation@old[:3,:3].T).as_rotvec()
        fingers=target[k+16:k+38]-current[k+16:k+38]
        required=max(required,float(np.max(np.abs(np.r_[displacement,spin,fingers])/scale[side*28:(side+1)*28])))
        if limits:
            caps=np.array([limits['wrist_m_s'],limits['rotation_rad_s'],limits['joint_rad_s']])
            if not np.isfinite(caps).all() or np.any(caps<=0) or limits['smoothing_seconds']<0:
                raise ValueError('Invalid deployment speed envelope')
            required=max(required,float(np.linalg.norm(displacement)/caps[0]),
                         float(np.linalg.norm(spin)/caps[1]),float(np.abs(fingers).max()/caps[2]))
    # Reserve smoothing time only when the reference cannot fit the usual tick.
    # Normal slow commands retain their original period and sampling behavior.
    if required>stride*dt+1e-9 and limits:
        required+=2*limits['smoothing_seconds']
    periods=max(1,int(np.ceil((required-1e-9)/(stride*dt))))
    maximum_periods=max(1,int(np.floor(maximum/(stride*dt)+1e-9)))
    return dict(steps=min(periods,maximum_periods)*stride,required_seconds=required,
                replan_at_deadline=periods>maximum_periods)
