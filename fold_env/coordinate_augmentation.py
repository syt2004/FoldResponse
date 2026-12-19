"""Exact passive origin changes for goal-local observations and action labels.

The physical state is unchanged. Paper, hand bodies, commanded wrists, material
goal positions and weighted release targets all change local origin together.
UV, velocities, rotations, fingers and world-frame support coordinates do not.
This is a coordinate symmetry, not a fabricated recovery trajectory.
"""
import torch


class GoalOriginTranslation:
    def __init__(self,shapes,stats,config):
        if config.get('version')!='passive_goal_origin_translation_v1':
            raise ValueError('Unknown goal-coordinate augmentation')
        self.radius=float(config['radius_m']);self.probability=float(config['probability'])
        if not 0<self.radius<=.1 or not 0<=self.probability<=1:
            raise ValueError('Invalid bounded goal-origin translation')
        n=shapes.get('paper',0)//8
        if (not n or shapes['paper']!=8*n or shapes.get('goal')!=8+6*n or
            shapes.get('constraint_release')!=4*n or shapes.get('hands')!=824 or
            shapes.get('control_targets')!=76):
            raise ValueError('Origin transform requires the registered complete local observation schema')
        self.n,self.stats=n,stats;self.offsets={};offset=0
        for k,size in sorted(shapes.items()):self.offsets[k]=offset;offset+=size
        self.width=offset

    def translate(self,observations,actions,translation):
        """Translate all local coordinates by Bx3; call with -translation to undo."""
        if translation.shape!=(len(observations),3) or actions.shape[-1]!=76:
            raise ValueError('Expected paired local absolute commands and Bx3 translation')
        s=self.stats;n=self.n;o=self.offsets
        raw=observations*s['obs_std']+s['obs_mean'];raw=raw.clone()
        paper=raw[...,o['paper']:o['paper']+8*n].reshape(*raw.shape[:2],n,8)
        paper[...,:3]+=translation[:,None,None,:]
        start=o['goal']+8+3*n
        raw[...,start:start+3*n].reshape(*raw.shape[:2],n,3).add_(translation[:,None,None,:])
        release=raw[...,o['constraint_release']:o['constraint_release']+4*n].reshape(*raw.shape[:2],n,4)
        release[...,1:]+=release[...,:1]*translation[:,None,None,:]
        bodies=raw[...,o['hands']:o['hands']+736].reshape(*raw.shape[:2],46,4,4)
        bodies[...,:3,3]+=translation[:,None,None,:]
        controls=raw[...,o['control_targets']:o['control_targets']+76]
        physical=actions*s['action_scale']+s['action_mean'];physical=physical.clone()
        for side in (0,38):
            xyz=slice(side+3,side+12,4)
            controls[...,xyz]+=translation[:,None,:]
            physical[...,xyz]+=translation[:,None,:]
        return (raw-s['obs_mean'])/s['obs_std'],(physical-s['action_mean'])/s['action_scale']

    def __call__(self,observations,actions):
        delta=torch.randn(len(observations),3,device=observations.device)
        delta/=delta.norm(dim=-1,keepdim=True).clamp_min(1e-9)
        chosen=torch.rand(len(observations),device=observations.device)<self.probability
        delta*=torch.rand(len(observations),1,device=observations.device)*self.radius*chosen[:,None]
        # No clipping: independently clipping positions would destroy symmetry.
        return self.translate(observations,actions,delta)
