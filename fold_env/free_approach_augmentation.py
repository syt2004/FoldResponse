"""Training-only free-hand route regularization, not simulated demonstrations.

Move a stationary open hand's past poses and smoothly bring the corresponding
future route back to the original grasp waypoint. Unlike fixed-label position
jitter, this does not demand an immediate jump back to the unperturbed start.
Labels from the first finger flexion onward, fingers and paper stay unchanged.
"""
import torch
from fold_env.diffusion_augmentation import FreeHandTranslationJitter


class FreeApproachTranslation(FreeHandTranslationJitter):
    def __init__(self,shapes,stats,config):
        if config.get('version')!='smooth_free_approach_targets_v1':
            raise ValueError('Unknown free approach augmentation')
        super().__init__(shapes,stats,.003,float(config['probability']),action_representation='absolute')
        self.broad_radius=float(config['maximum_translation_m'])
        self.minimum_open_ticks=int(config['minimum_open_ticks'])
        if not 0<self.broad_radius<=.1 or not 4<=self.minimum_open_ticks<=64:
            raise ValueError('Free approach requires bounded translation and a nontrivial open route')

    def __call__(self,observations,actions):
        s=self.stats;obs=observations.clone();target=actions.clone();h=actions.shape[1]
        ticks=torch.arange(h,device=obs.device)[None]
        for side_index,idx in enumerate(self.indices):
            grasp=observations[...,idx['grasp']]*s['obs_std'][idx['grasp']]+s['obs_mean'][idx['grasp']]
            joints=observations[...,idx['joints']]*s['obs_std'][idx['joints']]+s['obs_mean'][idx['joints']]
            eligible=(grasp.abs()<.01).all(1)&(joints.abs()<torch.pi/36).all(dim=(1,2))
            eligible&=(observations[...,idx['control']].abs()<9.8).all(dim=(1,2))
            eligible&=(observations[...,idx['bodies']].abs()<9.8).all(dim=(1,2))
            eligible&=torch.rand(len(obs),device=obs.device)<self.probability
            position=observations[...,idx['control']]*s['obs_std'][idx['control']]+s['obs_mean'][idx['control']]
            stationary=(position-position[:,-1:]).norm(dim=-1).amax(1)<=.001
            side=38*side_index
            future=actions[:,:,side+16:side+38]*s['action_scale'][side+16:side+38]+s['action_mean'][side+16:side+38]
            closing=future.abs().amax(-1)>=torch.pi/36
            first=torch.where(closing,ticks,torch.full_like(ticks,h)).amin(1)
            broad=eligible&stationary&(first>=self.minimum_open_ticks)
            delta=torch.randn(len(obs),3,device=obs.device)
            delta/=delta.norm(dim=-1,keepdim=True).clamp_min(1e-9)
            radius=torch.where(broad,self.broad_radius,self.radius)
            delta*=torch.rand(len(obs),1,device=obs.device)*radius[:,None]*eligible[:,None]
            obs[...,idx['control']]+=delta[:,None]/s['obs_std'][idx['control']]
            bodies=delta[:,None].expand(-1,23,-1).reshape(len(obs),1,69)
            obs[...,idx['bodies']]+=bodies/s['obs_std'][idx['bodies']]
            # Zero displacement at the first closed label and thereafter. If
            # all future labels are open, return by the last available label.
            duration=torch.minimum(first+1,torch.full_like(first,h)).clamp_min(1)
            t=((ticks+1)/duration[:,None]).clamp(0,1)
            blend=(1-3*t.square()+2*t.pow(3))*broad[:,None]
            target[:,:,idx['action']]+=blend[:,:,None]*delta[:,None]/s['action_scale'][idx['action']]
        return obs,target
