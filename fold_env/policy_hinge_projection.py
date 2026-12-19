"""Optional hybrid wrist constraint during an actually captured single-hand fold.

The policy chooses signed turn velocity and when to open. The constraint removes
motion away from the observed crease arc; it never assigns paper/hand states or
uses demonstrated robot trajectories.
"""
import numpy as np
from scipy.spatial.transform import Rotation

NEAR_GOAL_RELEASE_V1 = dict(version='observed_completion_v1',
    maximum_error_m=.015, moving_error_fraction=.25,
    maximum_paper_speed_m_s=.02, stable_seconds=.5)
BIMANUAL_NEAR_GOAL_RELEASE_V1 = dict(NEAR_GOAL_RELEASE_V1,scope='bimanual_only')

TWIST_PROJECTION_V2 = dict(version='observed_crease_twist_v2')


class HingeWristProjection:
    def __init__(self, scale, dt, limits, calibration, tolerance_degrees=8., near_goal_release=None,
                 twist_projection=False,bimanual=False):
        self.scale=np.asarray(scale);self.dt=dt;self.limits=limits
        self.indices=np.asarray(calibration['joint_indices'],int)
        self.closed=np.asarray(calibration['closed_joint_radians']['right'])
        self.bimanual=bool(bimanual)
        self.left_closed=np.asarray(calibration['closed_joint_radians']['left']) if bimanual else None
        self.tolerance=np.deg2rad(tolerance_degrees)
        self.active=False;self.operation=None;self.events=[];self.corrected_steps=0
        if near_goal_release is not None and near_goal_release not in (NEAR_GOAL_RELEASE_V1,BIMANUAL_NEAR_GOAL_RELEASE_V1):
            raise ValueError('Unknown near-goal hinge release contract')
        self.near_goal_release=near_goal_release
        self.twist_projection=twist_projection
        self.initial_error=None;self.near_goal_frames=0;self.geometric_release=False

    def apply(self, action, raw, holds, panel, intended, operation, step, measure=None):
        result=np.asarray(action,dtype=float).copy()
        if operation!=self.operation:
            self.operation=operation;self.active=False
            self.initial_error=None;self.near_goal_frames=0;self.geometric_release=False
        intended=np.asarray(intended)
        bimanual_eligible=(self.bimanual and holds['left']>0 and holds['right']>0
                and panel.get('single_side') is None
                and panel.get('constraint_frame')=='observed_crease_hinge_v1'
                and np.max(abs(intended[16:38][self.indices]-self.left_closed))<=self.tolerance
                and np.max(abs(intended[54:76][self.indices]-self.closed))<=self.tolerance)
        eligible=bimanual_eligible or (holds['right']>0 and holds['left']==0 and
                  panel.get('constraint_frame')=='observed_crease_hinge_v1' and
                  np.max(abs(intended[54:76][self.indices]-self.closed))<=self.tolerance)
        if self.near_goal_release and self.near_goal_release.get('scope')=='bimanual_only' and not bimanual_eligible:
            self.near_goal_frames=0
            self.geometric_release=False
        if self.near_goal_release and (self.near_goal_release.get('scope')!='bimanual_only' or bimanual_eligible):
            if measure is None or not np.isfinite([measure[k] for k in
                    ('moving_error_m','fixed_error_m','speed_ms')]).all():
                raise ValueError('Near-goal hinge release requires current measured geometry')
            if self.initial_error is None:self.initial_error=measure['moving_error_m']
            c=self.near_goal_release
            near=(eligible and self.initial_error>1e-8 and
                  measure['moving_error_m']<=c['moving_error_fraction']*self.initial_error and
                  max(measure['moving_error_m'],measure['fixed_error_m'])<=c['maximum_error_m'] and
                  measure['speed_ms']<=c['maximum_paper_speed_m_s'])
            self.near_goal_frames=self.near_goal_frames+1 if near else 0
            released=self.near_goal_frames*self.dt>=c['stable_seconds']
            if released!=self.geometric_release:
                self.events.append(dict(step=step,operation=operation,
                    event='near_goal_hinge_release' if released else 'near_goal_hinge_reengage',
                    measure=dict(measure),initial_error_m=self.initial_error))
            self.geometric_release=released
            # Only stop modifying the learned wrist command. Keep actual grasps,
            # paper constraints, collisions and every predicted finger unchanged.
            eligible=eligible and not released
        if not eligible:
            if self.active:self.events.append(dict(step=step,operation=operation,event='hinge_projection_end'))
            self.active=False
            return result
        if bimanual_eligible:
            return self.apply_bimanual(result,raw,panel,operation,step)
        axis=np.asarray(panel['hinge_axis'],float);origin=np.asarray(panel['hinge_origin'],float)
        if axis.shape!=(3,) or origin.shape!=(3,) or not np.isfinite([*axis,*origin]).all() or np.linalg.norm(axis)<1e-8:
            raise ValueError('Invalid observed crease hinge')
        axis=axis/np.linalg.norm(axis)
        wrist=np.asarray(raw['targets'])[38:54].reshape(4,4)
        # Preserve the signed angular intention after normal deployment limits.
        # The exact incremental circle, rather than an Euler tangent, prevents
        # accumulated radial drift. Only commanded velocities are modified.
        rate=float((result[31:34]*self.scale[31:34])@axis)
        if self.twist_projection:
            # Least-squares projection of BOTH learned translation and rotation
            # onto a one-dimensional rigid hinge twist. Normalize the two units
            # by the existing deployment limits, not a per-work fitted weight.
            # A translational folding intent must not disappear merely because
            # the predicted orientation has already reached its next waypoint.
            tangent=np.cross(axis,wrist[:3,3]-origin)
            length=self.limits['wrist_m_s']/self.limits['rotation_rad_s']
            velocity=result[28:31]*self.scale[28:31]
            rate=float((tangent@velocity+length**2*rate)/(tangent@tangent+length**2))
        radius=np.linalg.norm(np.cross(axis,wrist[:3,3]-origin))
        cap=min(self.limits['rotation_rad_s'],self.limits['wrist_m_s']/max(radius,1e-9))
        rate=np.clip(rate,-cap,cap)
        rotation=Rotation.from_rotvec(axis*rate*self.dt).as_matrix()
        following=origin+rotation@(wrist[:3,3]-origin)
        result[28:31]=(following-wrist[:3,3])/self.dt/self.scale[28:31]
        result[31:34]=axis*rate/self.scale[31:34]
        if not np.isfinite(result).all() or np.max(abs(result))>1.+1e-8:
            raise ValueError('Projected wrist command exceeds the physical action interface')
        self.corrected_steps+=1
        if not self.active:
            self.events.append(dict(step=step,operation=operation,event='hinge_projection_begin',
                                    axis=axis.tolist(),origin=origin.tolist(),radius_m=float(radius)))
        self.active=True
        return result

    def apply_bimanual(self, action, raw, panel, operation, step):
        """Project both learned wrist twists onto one observed crease motion.

        No desired angle, time or progress appears in the projection. Conflicting
        commands can cancel or reverse; predicted finger actions are untouched.
        """
        axis=np.asarray(panel['hinge_axis'],float);origin=np.asarray(panel['hinge_origin'],float)
        if axis.shape!=(3,) or origin.shape!=(3,) or not np.isfinite([*axis,*origin]).all() or np.linalg.norm(axis)<1e-8:
            raise ValueError('Invalid observed crease hinge')
        axis=axis/np.linalg.norm(axis)
        length=self.limits['wrist_m_s']/self.limits['rotation_rad_s']
        numerator=denominator=0.
        cap=self.limits['rotation_rad_s']
        wrists=[]
        for command_offset,action_offset in ((0,0),(38,28)):
            wrist=np.asarray(raw['targets'])[command_offset:command_offset+16].reshape(4,4)
            tangent=np.cross(axis,wrist[:3,3]-origin)
            velocity=action[action_offset:action_offset+3]*self.scale[action_offset:action_offset+3]
            spin=action[action_offset+3:action_offset+6]*self.scale[action_offset+3:action_offset+6]
            numerator+=tangent@velocity+length**2*(spin@axis)
            denominator+=tangent@tangent+length**2
            cap=min(cap,self.limits['wrist_m_s']/max(np.linalg.norm(tangent),1e-9))
            wrists.append((wrist,action_offset))
        rate=float(np.clip(numerator/denominator,-cap,cap))
        rotation=Rotation.from_rotvec(axis*rate*self.dt).as_matrix()
        result=action.copy()
        for wrist,offset in wrists:
            following=origin+rotation@(wrist[:3,3]-origin)
            result[offset:offset+3]=(following-wrist[:3,3])/self.dt/self.scale[offset:offset+3]
            result[offset+3:offset+6]=axis*rate/self.scale[offset+3:offset+6]
        if not np.isfinite(result).all() or np.max(abs(result))>1.+1e-8:
            raise ValueError('Projected bimanual command exceeds the physical action interface')
        self.corrected_steps+=1
        if not self.active:
            self.events.append(dict(step=step,operation=operation,event='bimanual_hinge_projection_begin',
                                    axis=axis.tolist(),origin=origin.tolist()))
        self.active=True
        return result
