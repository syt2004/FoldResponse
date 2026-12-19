"""Optional common contact correction for a learned bimanual policy.

This is a hybrid controller, not pure learned-action execution. It never sets
paper states or attachment IDs. A nearly closed, unattached hand may translate
toward nearby goal-selected real paper and finish a calibrated thumb/index
pinch. Opening intent and distant ungrasped hands pass through. Optional pinch
decoding maintains a calibrated closed target during a learned closed intent.
Optional observed-capture settling and folded-goal holding pause wrist velocity;
learned opening intent bypasses these holds unless the explicit release-wrist
guard waits for an actual attachment to clear. Finger opening is preserved.
"""
import numpy as np

from fold_env.policy_control import bounded_policy_action

STALLED_REACH_V1 = dict(version='observed_closed_hand_stall_v1',radius_m=.15,
                       stable_seconds=1.,maximum_speed_m_s=.02)
STALLED_REACH_V2 = dict(version='observed_closed_hand_stall_v2',radius_m=.15,
                       stable_seconds=1.,maximum_displacement_m=.02)
PRE_CAPTURE_HOLD_V1 = dict(version='near_material_wrist_settle_v1',radius_m=.018,
                           maximum_seconds=1.)
CLOSED_PAD_TARGET_V1 = 'observed_wrist_closed_pads_v1'
FLIP_CAPTURE_SYNC_V1 = dict(version='observed_single_capture_flip_wait_v1',
                           radius_m=.22, maximum_seconds=8.)

class ContactCorrection:
    def __init__(self, config, calibration, markers, scale, dt, limits, kinematics=None):
        self.config = dict(config)
        self.indices = np.asarray(calibration['joint_indices'], dtype=int)
        self.closed = {s: np.asarray(q) for s, q in calibration['closed_joint_radians'].items()}
        self.markers, self.scale, self.dt, self.limits = markers, np.asarray(scale), dt, limits
        self.kinematics=kinematics
        if config.get('closed_pad_target') not in (None,CLOSED_PAD_TARGET_V1):
            raise ValueError('Unsupported closed-pad contact target')
        if config.get('closed_pad_target') and (not config.get('decode_near_closed_pinch') or kinematics is None):
            raise ValueError('Closed-pad target requires learned pinch intent and actual hand kinematics')
        self.operation = None
        self.captured = set()
        self.capture_since = {}
        self.settling = set()
        self.fold_holding = set()
        self.previous = np.zeros(56)
        self.corrected_steps = 0
        self.events = []
        self.active = set()
        self.reach_observations={}
        self.reach_recovery=set()
        self.pre_capture_since={}
        self.flip_sync_steps=0
        self.flip_sync_active=False
        if config.get('flip_capture_sync') not in (None,FLIP_CAPTURE_SYNC_V1):
            raise ValueError('Unsupported flip capture coordination')
        if config.get('flip_capture_sync') and not config.get('decode_near_closed_pinch'):
            raise ValueError('Flip coordination requires learned pinch intent')
        if config.get('pre_capture_wrist_hold') not in (None,PRE_CAPTURE_HOLD_V1):
            raise ValueError('Unsupported pre-capture wrist hold')
        if config.get('stalled_reach') and (config['stalled_reach'] not in (STALLED_REACH_V1,STALLED_REACH_V2) or not config.get('decode_near_closed_pinch')):
            raise ValueError('Unsupported observed stalled-reach contract')
        if (self.indices.tolist() != [0, 1, 2, 3, 5, 6]
                or not 0 < config['radius_m'] <= .06
                or not 0 < config['speed_m_s'] <= .04
                or not 0 < config['pose_tolerance_degrees'] <= 8):
            raise ValueError('Unsupported common contact correction envelope')
        if not 0 <= config.get('settle_seconds',0.) <= 2.:
            raise ValueError('Invalid observed-grasp settling interval')
        if not 0 <= config.get('folded_wrist_hold_m',0.) <= .05:
            raise ValueError('Invalid folded-wrist holding tolerance')
        if config.get('folded_wrist_hold_m') and not config.get('decode_near_closed_pinch'):
            raise ValueError('Folded-wrist hold requires learned pinch intent')
        if config.get('hold_wrist_until_release') not in (None,True) or (
                config.get('hold_wrist_until_release') and not config.get('folded_wrist_hold_m')):
            raise ValueError('Release-wrist hold requires an existing folded-goal hold')

    def apply(self, action, raw, holds, allowed, operation, step, intended_command=None,
              fold_measure=None, operation_kind=None):
        proposed = np.asarray(action, dtype=float)
        result = proposed.copy()
        decode_pinch=self.config.get('decode_near_closed_pinch',False)
        if decode_pinch:
            intended_command=np.asarray(intended_command)
            if intended_command.shape!=(76,) or not np.isfinite(intended_command).all():
                raise ValueError('Hybrid pinch decoder requires the actual learned command')
        if self.operation != operation:
            self.operation = operation
            self.captured.clear()
            self.active.clear()
            self.capture_since.clear();self.settling.clear()
            self.fold_holding.clear()
            self.reach_observations.clear();self.reach_recovery.clear()
            self.pre_capture_since.clear()
            self.flip_sync_steps=0;self.flip_sync_active=False
        self.captured.update(s for s in ('left', 'right') if holds[s] > 0)
        for side in ('left','right'):
            if holds[side]>0:self.capture_since.setdefault(side,step)
            else:self.capture_since.pop(side,None)
        paper = np.asarray(raw['paper_positions'])
        eligible = np.ones(len(paper), bool) if allowed is None else np.asarray(allowed, bool)
        if eligible.shape != (len(paper),):
            raise ValueError('Contact correction needs the current physical material mask')
        ids = np.flatnonzero(eligible)
        active = set()
        settling = set()
        fold_holding = set()
        sync=self.config.get('flip_capture_sync')
        sync_available=bool(sync and operation_kind=='flip' and
            bool(holds['left']) != bool(holds['right']) and
            self.flip_sync_steps*self.dt<sync['maximum_seconds'] and
            all(np.max(np.abs(intended_command[h*38+16:h*38+38][self.indices]-self.closed[side]))
                <=np.deg2rad(self.config['pose_tolerance_degrees'])
                for h,side in enumerate(('left','right'))))
        sync_active=False
        sync_distance=None
        for h, side in enumerate(('left', 'right')):
            base = h * 28
            joints = np.asarray(raw['targets'])[h*38+16:h*38+38]
            # An opening policy must always be free to release. Once a real
            # capture has occurred, stop geometric wrist correction this operation.
            if decode_pinch:
                intended=intended_command[h*38+16:h*38+38]
                opening=np.max(np.abs(intended[self.indices]-self.closed[side]))>np.deg2rad(self.config['pose_tolerance_degrees'])
            else:
                opening = proposed[base+6] * self.scale[base+6] < -.02
            close = np.max(np.abs(joints[self.indices]-self.closed[side])) <= np.deg2rad(self.config['pose_tolerance_degrees'])
            if (opening and self.config.get('hold_wrist_until_release') and holds[side]>0
                    and fold_measure is not None and
                    max(fold_measure['moving_error_m'],fold_measure['fixed_error_m'])<.06):
                # Do not pull an attached sheet while its fingers are opening.
                # Only commanded wrist velocity pauses; all learned finger
                # commands and the native capture/release decisions remain.
                # Use the existing geometric completion envelope for release:
                # tiny settling drift across the 5 cm pressing-stop threshold
                # must not re-enable pulling on an attached sheet.
                result[base:base+6]=0.
                fold_holding.add(side)
                if side not in self.fold_holding:
                    self.events.append(dict(step=step,operation=operation,side=side,
                        event='folded_wrist_hold_begin',measure=dict(fold_measure),opening=True))
            if (side in self.captured and not decode_pinch) or opening or not close or not len(ids):
                self.reach_observations.pop(side,None);self.reach_recovery.discard(side)
                continue
            # Quantize only the nearly closed thumb/index intent. Otherwise a
            # small regression bias can cross the native release gap immediately
            # after capture. Actual opening targets always bypass this decoder.
            if side in self.captured and decode_pinch:
                self.reach_observations.pop(side,None);self.reach_recovery.discard(side)
                channels=base+6+self.indices
                result[channels]=8.*(self.closed[side]-joints[self.indices])/self.scale[channels]
                if side in self.capture_since and (step-self.capture_since[side])*self.dt < self.config.get('settle_seconds',0.):
                    # Hold the commanded wrist while the native grasp settles.
                    # The simulator continues advancing; opening intent already
                    # bypassed this branch, and no teacher clock is involved.
                    result[base:base+6]=0.
                    settling.add(side)
                    if side not in self.settling:
                        self.events.append(dict(step=step,operation=operation,side=side,event='grasp_settle_begin'))
                tolerance=self.config.get('folded_wrist_hold_m',0.)
                if (tolerance and holds[side]>0 and fold_measure is not None and
                        max(fold_measure['moving_error_m'],fold_measure['fixed_error_m'])<tolerance):
                    # Stop advancing an already folded, still pinched sheet.
                    # Only wrist velocity is held; learned finger opening always
                    # bypasses this branch. No pose or paper state is assigned.
                    result[base:base+6]=0.
                    fold_holding.add(side)
                    if side not in self.fold_holding:
                        self.events.append(dict(step=step,operation=operation,side=side,
                            event='folded_wrist_hold_begin',measure=dict(fold_measure)))
                active.add(side)
                if side not in self.active:
                    self.events.append(dict(step=step,operation=operation,side=side,event='pinch_decode_begin'))
                continue
            hand = np.asarray(raw['hand_transforms'])[h]
            marks = self.markers[side]
            points = [(hand[b] @ np.r_[p, 1])[:3] for b, p, _ in marks]
            normals = [hand[b, :3, :3] @ n for b, _, n in marks]
            if normals[0] @ normals[1] >= -.5:
                self.reach_observations.pop(side,None);self.reach_recovery.discard(side)
                continue
            midpoint = np.mean(points, axis=0)
            if self.config.get('closed_pad_target'):
                # With contact-blocked fingers the current pad midpoint can
                # already touch paper while the eventual pinch remains outside
                # it. Aim the calibrated closed pads using the OBSERVED wrist.
                # This changes only bounded wrist velocity: native joints,
                # paper, contact tests and attachment acquisition remain intact.
                kin=self.kinematics[side];root=kin.meta['root_body']
                wrist=hand[root]@np.linalg.inv(kin.rest[root])
                closed_joints=joints.copy();closed_joints[self.indices]=self.closed[side]
                closed_hand=kin.fk(closed_joints,wrist)
                midpoint=np.mean([(closed_hand[b]@np.r_[p,1])[:3] for b,p,_ in marks],axis=0)
            distance = np.linalg.norm(paper[ids]-midpoint, axis=1)
            selected = int(ids[np.argmin(distance)])
            error = paper[selected]-midpoint
            norm = np.linalg.norm(error)
            radius=self.config['radius_m']
            if sync_available and not holds[side] and norm<=sync['radius_m']:
                # Both fingers are already commanded closed by the policy.
                # Help the missing local grasp reach observed material before
                # allowing the captured wrist to consume its learned flip path.
                # No target paper pose or programmed turning motion is used.
                radius=sync['radius_m'];sync_active=True;sync_distance=float(norm)
            recovery=self.config.get('stalled_reach')
            if recovery:
                previous=self.reach_observations.get(side)
                frames=0
                if recovery['version']==STALLED_REACH_V2['version']:
                    # A stationary learned waypoint may oscillate at every
                    # replan. Judge its bounded physical displacement across
                    # the interval, not a fragile per-frame velocity threshold.
                    anchor,start_step,_=previous if previous is not None else (midpoint,step,0)
                    if np.linalg.norm(midpoint-anchor)>recovery['maximum_displacement_m']:
                        anchor,start_step=midpoint,step
                    frames=step-start_step
                    self.reach_observations[side]=(anchor.copy(),start_step,frames)
                elif previous is not None:
                    location,last_step,count=previous
                    elapsed=(step-last_step)*self.dt
                    if elapsed>0 and np.linalg.norm(midpoint-location)/elapsed<=recovery['maximum_speed_m_s']:
                        frames=count+step-last_step
                if recovery['version']==STALLED_REACH_V1['version']:
                    self.reach_observations[side]=(midpoint.copy(),step,frames)
                if norm>recovery['radius_m']:
                    self.reach_recovery.discard(side)
                elif frames*self.dt>=recovery['stable_seconds'] and side not in self.reach_recovery and norm>radius:
                    self.reach_recovery.add(side)
                    self.events.append(dict(step=step,operation=operation,side=side,
                        event='stalled_reach_begin',distance_m=float(norm),material_vertex=selected))
                if side in self.reach_recovery:radius=max(radius,recovery['radius_m'])
            if norm > radius:
                continue
            velocity = error * 2.
            velocity *= min(1., self.config['speed_m_s']/max(np.linalg.norm(velocity), 1e-12))
            result[base:base+3] = velocity / self.scale[base:base+3]
            result[base+3:base+6] = 0.
            # One bounded pause when the actual pinch midpoint first reaches
            # capturable material. Continue finger intent and native contacts;
            # do not chase the vertex while the closing fingers settle.
            hold=self.config.get('pre_capture_wrist_hold')
            if hold and norm<=hold['radius_m']:
                if side not in self.pre_capture_since:
                    self.pre_capture_since[side]=step
                    self.events.append(dict(step=step,operation=operation,side=side,
                        event='pre_capture_wrist_hold_begin',distance_m=float(norm)))
                if (step-self.pre_capture_since[side])*self.dt<hold['maximum_seconds']:
                    result[base:base+6]=0.
            channels = base+6+self.indices
            result[channels] = 8.*(self.closed[side]-joints[self.indices])/self.scale[channels]
            active.add(side)
            if side not in self.active:
                self.events.append(dict(step=step, operation=operation, side=side,
                    event='contact_correction_begin', distance_m=float(norm), material_vertex=selected))
        if sync_active:
            self.flip_sync_steps+=1
            for h,side in enumerate(('left','right')):
                if holds[side]:result[h*28:h*28+6]=0.
        if sync_active!=self.flip_sync_active:
            self.events.append(dict(step=step,operation=operation,
                event='flip_capture_sync_begin' if sync_active else 'flip_capture_sync_end',
                waited_seconds=self.flip_sync_steps*self.dt,distance_m=sync_distance))
        self.flip_sync_active=sync_active
        for side in self.active-active:
            self.events.append(dict(step=step, operation=operation, side=side,
                event='contact_correction_end', captured=side in self.captured))
        for side in self.settling-settling:
            self.events.append(dict(step=step,operation=operation,side=side,event='grasp_settle_end'))
        for side in self.fold_holding-fold_holding:
            self.events.append(dict(step=step,operation=operation,side=side,event='folded_wrist_hold_end'))
        self.active = active
        self.settling = settling
        self.fold_holding = fold_holding
        if active or fold_holding:
            result = bounded_policy_action(result, self.previous, self.scale, self.dt, self.limits)
            self.corrected_steps += 1
        self.previous = result.copy()
        return result
