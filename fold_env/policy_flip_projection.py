"""Keep two captured wrists compatible with their existing rigid paper carrier.

The policy supplies the motion and finger commands. This projects wrist motion
onto a common rigid displacement; it supplies no target pose or flip schedule.
"""
import numpy as np
from scipy.spatial.transform import Rotation


FLIP_WRIST_PROJECTION_V1 = dict(version='captured_two_wrist_rigid_twist_v1')


class FlipWristProjection:
    def __init__(self, scale, dt, limits, calibration, tolerance_degrees=8.):
        self.scale=np.asarray(scale, dtype=float)
        self.dt=float(dt)
        self.limits=limits
        self.indices=np.asarray(calibration['joint_indices'], dtype=int)
        self.closed={side:np.asarray(calibration['closed_joint_radians'][side])
                     for side in ('left','right')}
        self.tolerance=np.deg2rad(tolerance_degrees)
        self.events=[]
        self.corrected_steps=0
        self.active=False
        self.operation=None

    def apply(self, action, raw, holds, intended, operation_kind, operation, step):
        result=np.asarray(action, dtype=float).copy()
        if operation!=self.operation:
            self.active=False
            self.operation=operation
        eligible=(operation_kind=='flip' and holds['left']>0 and holds['right']>0
                  and intended is not None)
        if eligible:
            intended=np.asarray(intended)
            eligible=all(np.max(abs(intended[offset+16:offset+38][self.indices]
                                   -self.closed[side]))<=self.tolerance
                         for side,offset in (('left',0),('right',38)))
        if not eligible:
            if self.active:
                self.events.append(dict(step=step,operation=operation,event='flip_projection_end'))
            self.active=False
            return result

        wrists=[np.asarray(raw['targets'])[offset:offset+16].reshape(4,4)
                for offset in (0,38)]
        center=np.mean([w[:3,3] for w in wrists],axis=0)
        # Weighted least squares in translation units, using existing decoder
        # speed limits for the angular/linear conversion, as for hinge control.
        length=self.limits['wrist_m_s']/self.limits['rotation_rad_s']
        matrices=[]; desired=[]
        for wrist,offset in zip(wrists,(0,28)):
            x,y,z=wrist[:3,3]-center
            cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
            matrices.extend((np.c_[np.eye(3),-cross],
                             np.c_[np.zeros((3,3)),length*np.eye(3)]))
            desired.extend((result[offset:offset+3]*self.scale[offset:offset+3],
                            length*result[offset+3:offset+6]*self.scale[offset+3:offset+6]))
        twist=np.linalg.lstsq(np.concatenate(matrices),np.concatenate(desired),rcond=None)[0]
        translation,spin=twist[:3],twist[3:]
        # One common scale preserves compatibility. The triangle bound also
        # bounds finite-step chord velocity, including simultaneous translation.
        speed_bound=max(np.linalg.norm(translation)+np.linalg.norm(np.cross(spin,w[:3,3]-center))
                        for w in wrists)
        scale=min(1.,self.limits['wrist_m_s']/max(speed_bound,1e-12),
                  self.limits['rotation_rad_s']/max(np.linalg.norm(spin),1e-12))
        translation=translation*scale;spin=spin*scale
        rotation=Rotation.from_rotvec(spin*self.dt).as_matrix()
        for wrist,offset in zip(wrists,(0,28)):
            following=center+translation*self.dt+rotation@(wrist[:3,3]-center)
            result[offset:offset+3]=(following-wrist[:3,3])/self.dt/self.scale[offset:offset+3]
            result[offset+3:offset+6]=spin/self.scale[offset+3:offset+6]
        if not np.isfinite(result).all() or np.max(abs(result))>1.+1e-8:
            raise ValueError('Projected flip command exceeds the physical action interface')
        self.corrected_steps+=1
        if not self.active:
            self.events.append(dict(step=step,operation=operation,event='flip_projection_begin',
                                    wrist_separation_m=float(np.linalg.norm(wrists[1][:3,3]-wrists[0][:3,3]))))
        self.active=True
        return result
