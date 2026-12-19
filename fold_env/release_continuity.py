"""Explicit release guards verified with native local forecast diagnostics."""
import numpy as np

GRIP_STRENGTH_CONTINUITY_V1='preserve_grip_multiplier_through_fade_v1'
RELEASE_CONTACT_PAUSE_V1=dict(version='released_contact_finger_pause_v1',minimum_wrist_speed_m_s=.001)


class FadingGripStrength:
    """Keep a released fingertip's multiplier until its existing fade ends."""
    def __init__(self,vertices):
        self.vertices=vertices
        self.restore(None)

    def restore(self,state,grasp_states=None):
        self.previous=set(i for s in (grasp_states or {}).values() for i in s['ids']) if state is None else set(state['previous'])
        self.fading=set() if state is None else set(state['fading'])
        if any(type(i) is not int or not 0<=i<self.vertices for i in self.previous|self.fading):
            raise ValueError('Invalid release-strength material IDs')
        self.events=[]

    def snapshot(self):
        return dict(previous=sorted(self.previous),fading=sorted(self.fading))

    def apply(self,weights,states,release_weights,frame):
        weights=np.asarray(weights).copy();release_weights=np.asarray(release_weights)
        if (weights.shape!=(self.vertices,) or release_weights.shape!=weights.shape
                or not np.isfinite(weights).all() or not np.isfinite(release_weights).all()):
            raise ValueError('Invalid release-strength arrays')
        current={i for s in states.values() for i in s['ids']}
        newly_released=self.previous-current
        self.fading.update(newly_released)
        if newly_released:self.events.append(dict(frame=int(frame),ids=sorted(newly_released)))
        self.previous=current
        self.fading.difference_update(i for i in list(self.fading) if release_weights[i]==0)
        if self.fading:weights[list(self.fading)]=1.
        return weights


class ReleasedFingerContactPause:
    """Pause commanded fingers during learned wrist withdrawal, after release."""
    def __init__(self,scale,config):
        self.scale=np.asarray(scale)
        if config!=RELEASE_CONTACT_PAUSE_V1 or self.scale.shape!=(56,):
            raise ValueError('Unknown released-finger contact pause')
        self.config=dict(config);self.operation=None;self.captured=set()
        self.active=set();self.corrected_steps=0;self.events=[]

    def apply(self,action,captures,contacts,operation,step):
        result=np.asarray(action,dtype=float).copy()
        if result.shape!=(56,) or not np.isfinite(result).all():
            raise ValueError('Invalid released-finger action')
        if operation!=self.operation:
            self.operation=operation;self.captured.clear();self.active.clear()
        self.captured.update(s for s,n in captures.items() if n)
        active=set()
        for h,side in enumerate(('left','right')):
            base=h*28
            if (side in self.captured and captures[side]==0 and contacts[side]>0 and
                    np.linalg.norm(result[base:base+3]*self.scale[base:base+3])>self.config['minimum_wrist_speed_m_s']):
                result[base+6:base+28]=0.;active.add(side)
        if active!=self.active:self.events.append(dict(step=step,operation=operation,hands=sorted(active)))
        self.active=active;self.corrected_steps+=bool(active)
        return result
