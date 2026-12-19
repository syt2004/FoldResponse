"""Observed hand motion at a learned-policy operation boundary."""
import numpy as np

INTERMEDIATE_FREE_MOTION_V1='released_open_hands_v1'


def observed_handoff_ready(grasp_seen,holds,support_clear,release_clear,palm_gate,
                          wrists_settled,measure,tolerance,*,final_operation,motion_profile=None):
    if motion_profile not in (None,INTERMEDIATE_FREE_MOTION_V1):
        raise ValueError('Unknown intermediate handoff motion profile')
    motion_ready=wrists_settled or (motion_profile==INTERMEDIATE_FREE_MOTION_V1 and not final_operation)
    return bool(grasp_seen and sum(holds)==0 and support_clear and release_clear and palm_gate and motion_ready
        and max(measure['moving_error_m'],measure['fixed_error_m'])<tolerance and measure['speed_ms']<.05)


def wrist_motion(before, after, seconds):
    before, after = np.asarray(before), np.asarray(after)
    if before.shape != (2,4,4) or after.shape != (2,4,4) or seconds <= 0:
        raise ValueError('Expected two wrist poses and a positive observation interval')
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError('Nonfinite observed wrist pose')
    def rotations(pose):
        u,_,v=np.linalg.svd(pose[:,:3,:3])
        sign=np.ones((2,3));sign[:,-1]=np.linalg.det(u@v)
        return (u*sign[:,None,:])@v
    relative=rotations(after)@rotations(before).transpose(0,2,1)
    angle=np.arccos(np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1))
    translation=np.linalg.norm(after[:,:3,3]-before[:,:3,3],axis=1)/seconds
    return dict(translation_m_s=translation.tolist(),rotation_rad_s=(angle/seconds).tolist())
