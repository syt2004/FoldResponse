"""Optional measured terminal fold correction for the existing hybrid executor.

Only an already captured, nearly rigid moving panel is eligible. The controller
adds bounded wrist hinge motion from measured material error. V1/V2 preserve
finger commands; explicit V3 may delay a learned release until the existing
geometric gate is met. No physical states or demonstrated actions are assigned.
"""
import numpy as np
from scipy.spatial.transform import Rotation

TERMINAL_FOLD_FEEDBACK_V1=dict(version='measured_terminal_fold_angle_v1',
    maximum_moving_error_m=.15,maximum_fixed_error_m=.03,
    maximum_rigid_residual_m=.02,maximum_angle_degrees=45.,minimum_axis_alignment=.95,
    minimum_moving_error_m=.03,gain_s_inverse=.5,maximum_correction_rad_s=.15)
TERMINAL_FOLD_FEEDBACK_V2=dict(TERMINAL_FOLD_FEEDBACK_V1,
    version='measured_terminal_fold_servo_v2',minimum_moving_error_m=0.,hold_error_m=.03)
TERMINAL_FOLD_FEEDBACK_V3=dict(TERMINAL_FOLD_FEEDBACK_V2,
    version='measured_terminal_fold_release_guard_v3',release_error_m=.06,
    maximum_release_delay_seconds=12.)
TERMINAL_FOLD_FEEDBACK_V4=dict(TERMINAL_FOLD_FEEDBACK_V3,
    version='measured_terminal_fold_completion_v4',hold_error_m=.015,release_error_m=.02)
TERMINAL_FOLD_FEEDBACK_V5=dict(TERMINAL_FOLD_FEEDBACK_V4,
    version='measured_terminal_fold_budget_v5',maximum_angle_degrees=54.,
    maximum_remaining_turn_fraction=.30)
TERMINAL_SERVO_CONFIGS=(TERMINAL_FOLD_FEEDBACK_V2,TERMINAL_FOLD_FEEDBACK_V3,
                       TERMINAL_FOLD_FEEDBACK_V4,TERMINAL_FOLD_FEEDBACK_V5)
TERMINAL_RELEASE_GUARDS=(TERMINAL_FOLD_FEEDBACK_V3,TERMINAL_FOLD_FEEDBACK_V4,TERMINAL_FOLD_FEEDBACK_V5)
TERMINAL_FOLD_FEEDBACK_CONFIGS=(TERMINAL_FOLD_FEEDBACK_V1,*TERMINAL_SERVO_CONFIGS)


def terminal_fold_error(goal,positions,axis,config,unfold_hold_tolerance=None):
    if config not in TERMINAL_FOLD_FEEDBACK_CONFIGS:raise ValueError('Unknown terminal fold feedback')
    if unfold_hold_tolerance is not None and (unfold_hold_tolerance != .08 or
            goal.operation != 'unfold' or config != TERMINAL_FOLD_FEEDBACK_V2):
        raise ValueError('Only the declared intermediate unfold hold is supported')
    if goal.operation not in ('fold','unfold'):return None
    moving=np.asarray(goal.moving,bool);fixed=np.asarray(goal.fixed,bool)
    if min(moving.sum(),fixed.sum())<3:return None
    x=np.asarray(positions);target=np.asarray(goal.target_positions)
    axis=np.asarray(axis,dtype=float);axis=axis/np.linalg.norm(axis)
    def fit(a,b,mask):
        am=a[mask].mean(0);bm=b[mask].mean(0)
        u,s,v=np.linalg.svd((a[mask]-am).T@(b[mask]-bm))
        if s[1]<1e-12:return None,None
        rotation=u@np.diag([1.,1.,np.linalg.det(u@v)])@v
        return (a-am)@rotation+bm,rotation
    aligned,_=fit(target,x,fixed)
    if aligned is None:return None
    error=np.linalg.norm(x-aligned,axis=1)
    me=float(np.quantile(error[moving],.9));fe=float(np.quantile(error[fixed],.9))
    if not config['minimum_moving_error_m']<me<config['maximum_moving_error_m'] or fe>config['maximum_fixed_error_m']:
        return None
    moved,rotation=fit(aligned,x,moving)
    if moved is None:return None
    residual=float(np.sqrt(np.mean(np.sum((moved[moving]-x[moving])**2,axis=1))))
    vector=-Rotation.from_matrix(rotation.T).as_rotvec()
    angle=float(np.linalg.norm(vector));signed=float(vector@axis)
    if config.get('maximum_remaining_turn_fraction') is not None:
        turn=abs(float(goal.angle_rad))
        if not np.isfinite(turn) or not 0<turn<=np.pi:
            raise ValueError('Terminal motion budget requires a valid declared fold angle')
        # This bounds the remaining target angle at admission. It does not
        # claim a percentage of model contribution or account for shape aids.
        budget=min(np.deg2rad(config['maximum_angle_degrees']),
                   turn*config['maximum_remaining_turn_fraction'])
        if angle>budget:return None
    if (config in TERMINAL_SERVO_CONFIGS and me<=(unfold_hold_tolerance or config['hold_error_m']) and
            residual<=config['maximum_rigid_residual_m']):
        return dict(signed_angle_rad=0.,moving_error_m=me,fixed_error_m=fe,rigid_residual_m=residual)
    if (residual>config['maximum_rigid_residual_m'] or angle<1e-8 or
            angle>np.deg2rad(config['maximum_angle_degrees']) or
            abs(signed)/angle<config['minimum_axis_alignment']):return None
    return dict(signed_angle_rad=signed,moving_error_m=me,fixed_error_m=fe,rigid_residual_m=residual)


class TerminalFoldFeedback:
    def __init__(self,scale,dt,limits,config):
        if config not in TERMINAL_FOLD_FEEDBACK_CONFIGS:raise ValueError('Unknown terminal fold feedback')
        self.scale=np.asarray(scale);self.dt=dt;self.limits=limits;self.config=config
        self.corrected_steps=0;self.events=[];self.active=False;self.operation=None
        self.last_measure=None
        self.held_hinge_seen=False;self.release_delay_steps=0;self.release_delaying=False

    def apply(self,action,raw,holds,panel,goal,positions,hinge_active,operation,step,unfold_hold_tolerance=None):
        result=np.asarray(action,dtype=float).copy()
        guarded=self.config in TERMINAL_RELEASE_GUARDS
        if operation!=self.operation:
            self.active=False;self.operation=operation
            self.held_hinge_seen=False;self.release_delay_steps=0;self.release_delaying=False
        both=holds['left']>0 and holds['right']>0
        self.held_hinge_seen=self.held_hinge_seen or bool(hinge_active and holds['right']>0)
        eligible=bool((hinge_active or (guarded and self.held_hinge_seen)) and holds['right']>0 and
                      panel.get('constraint_frame')=='observed_crease_hinge_v1')
        if guarded and goal.operation!='fold':eligible=False
        measured=terminal_fold_error(goal,positions,panel['hinge_axis'],self.config,unfold_hold_tolerance) if eligible else None
        self.last_measure=measured
        if measured is None:
            if self.active:self.events.append(dict(step=step,operation=operation,event='terminal_feedback_end'))
            self.active=False;return result
        axis=np.array(panel['hinge_axis'],dtype=float,copy=True);axis/=np.linalg.norm(axis)
        origin=np.asarray(panel['hinge_origin'],dtype=float)
        sides=[(0,0),(38,28)] if both else [(38,28)]
        delaying=False
        if guarded and measured['moving_error_m']>self.config['release_error_m']:
            for co,ao in sides:
                commanded=np.asarray(raw['targets'])[co+16:co+38]
                finger_velocity=result[ao+6:ao+28]*self.scale[ao+6:ao+28]
                if np.any(commanded*finger_velocity < -1e-8):
                    # Hold the current learned command, never insert a grip pose
                    # or assign actual joints/attachment state. The terminal
                    # wrist servo continues the observed crease motion.
                    result[ao+6:ao+28]=0.;delaying=True
            if delaying:
                self.release_delay_steps+=1
                if self.release_delay_steps*self.dt>self.config['maximum_release_delay_seconds']:
                    raise RuntimeError('Measured terminal fold release delay exceeded12seconds')
        if delaying!=self.release_delaying:
            self.events.append(dict(step=step,operation=operation,
                event='learned_release_delay_begin' if delaying else 'learned_release_delay_end',
                moving_error_m=measured['moving_error_m']))
        self.release_delaying=delaying
        addition=float(np.clip(self.config['gain_s_inverse']*measured['signed_angle_rad'],
                               -self.config['maximum_correction_rad_s'],self.config['maximum_correction_rad_s']))
        # Input has already been projected onto one common hinge rate.
        offset=sides[0][1];rate=float((result[offset+3:offset+6]*self.scale[offset+3:offset+6])@axis)
        cap=self.limits['rotation_rad_s']
        for co,ao in sides:
            wrist=np.asarray(raw['targets'])[co:co+16].reshape(4,4)
            radius=np.linalg.norm(np.cross(axis,wrist[:3,3]-origin))
            cap=min(cap,self.limits['wrist_m_s']/max(radius,1e-9))
        prior_rate=rate
        # V2 is explicitly a goal-feedback hybrid, not pure policy execution:
        # use a bounded terminal servo while the panel is near the goal and
        # nearly rigid. It cannot be canceled by the learned wrist equilibrium.
        # Hold within the declared control target while the policy chooses
        # finger release. V4 refines the internal target; admission stays6cm.
        requested_rate=addition if self.config in TERMINAL_SERVO_CONFIGS else rate+addition
        rate=float(np.clip(requested_rate,-cap,cap));rotation=Rotation.from_rotvec(axis*rate*self.dt).as_matrix()
        self.last_measure=dict(measured,learned_hinge_rate_rad_s=prior_rate,
                               feedback_rad_s=addition,applied_hinge_rate_rad_s=rate)
        for co,ao in sides:
            wrist=np.asarray(raw['targets'])[co:co+16].reshape(4,4)
            following=origin+rotation@(wrist[:3,3]-origin)
            result[ao:ao+3]=(following-wrist[:3,3])/self.dt/self.scale[ao:ao+3]
            result[ao+3:ao+6]=axis*rate/self.scale[ao+3:ao+6]
        if not np.isfinite(result).all() or np.max(abs(result))>1.+1e-8:
            raise ValueError('Terminal feedback exceeds action interface')
        self.corrected_steps+=1
        if not self.active:self.events.append(dict(step=step,operation=operation,event='terminal_feedback_begin',**measured))
        self.active=True;return result
