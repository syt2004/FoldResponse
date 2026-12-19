"""Train-only objectives. Deployed policies import just the material encoder."""
import hashlib
import copy
from pathlib import Path
import numpy as np
import torch

from fold_env.material_response import metric_loss,response_distance,slices,triplets
from fold_env.response_data import load_branches


def initialize_response(model,cfg,shapes):
    path=Path(cfg['encoder'])
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload['shapes']!=shapes or not payload['metrics']['action_effective']:
        raise ValueError('Response checkpoint failed schema or held-out action checks')
    model.material_encoder.load_state_dict(payload['encoder'],strict=True)
    return dict(checkpoint=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                components=['material_encoder'],unet='fresh',optimizer='fresh',policy_step=0)


def parameter_groups(model,config):
    cfg=config.get('material_response')
    if not cfg:
        return model.parameters()
    primary=[p for n,p in model.named_parameters() if not n.startswith('material_encoder.')]
    return [dict(params=primary),dict(params=list(model.material_encoder.parameters()),
                                    lr=config['learning_rate']*cfg['encoder_lr_ratio'])]


class ResponseTraining:
    def __init__(self,model,stats,config,device):
        self.cfg=config.get('material_response')
        self.correction=config.get('response_distillation')
        self.stats=stats
        self.device=device
        if self.cfg and self.cfg['metric_weight']:
            train,_,_,shapes=load_branches(self.cfg['branches'])
            ckpt=torch.load(self.cfg['encoder'],map_location='cpu',weights_only=False)
            if ckpt['split']['train']!=[r['name'] for r in train]:
                raise ValueError('Supervision changed after pretraining')
            def stacked(k):
                return torch.as_tensor(np.stack([x[k] for x in train]),device=device,dtype=torch.float32)
            self.raw=stacked('state')
            dist,valid=response_distance(self.raw,stacked('flow'),stacked('contact'),slices(shapes))
            works=sorted({x['meta']['task'] for x in train})
            codes=torch.tensor([works.index(x['meta']['task']) for x in train],device=device)
            pairing=config.get('response_training_pairing','extreme')
            if pairing not in ('extreme','near_pose'):
                raise ValueError('Unknown response pairing')
            pose=self.raw[:,-1,slices(shapes)['control_targets']] if pairing=='near_pose' else None
            self.pairs=triplets(dist,valid,codes,pose)
            if not len(self.pairs):
                raise ValueError('Missing cross-work response comparisons')
            self.indices=torch.arange(48,device=device).reshape(-1,3)
            with torch.no_grad():
                encoder=copy.deepcopy(model.material_encoder).eval()
                encoder.load_state_dict(ckpt['encoder'])
                self.anchor=encoder(self.raw).detach()
        if self.correction:
            path=Path(self.correction['data'])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=self.correction['sha256']:
                raise ValueError('Correction data changed after verification')
            with np.load(self.correction['data'],allow_pickle=False) as a:
                if not a['verified'].all() or not (a['gain']>0).all() or not (a['split']=='train').all():
                    raise ValueError('Only verified training corrections can enter distillation')
                if not set(a['work'].tolist())<=set(self.correction['train_works']):
                    raise ValueError('Non-training work in corrections')
                raw=torch.as_tensor(a['state'],device=device,dtype=torch.float32)
                cmd=torch.as_tensor(a['commands'],device=device,dtype=torch.float32)
                self.correct_obs=((raw-stats['obs_mean'])/stats['obs_std']).clamp(-10,10)
                self.correct_actions=cmd.new_zeros((len(cmd),config['prediction_steps'],76))
                self.correct_actions[:,:cmd.shape[1]]=(cmd-stats['action_mean'])/stats['action_scale']
                self.length=torch.as_tensor(a['length'],device=device,dtype=torch.long)
                if not ((self.length>0)&(self.length<=cmd.shape[1])).all():
                    raise ValueError('Correction mask exceeds verified length')

    def schedule(self,model,optimizer,step):
        if self.cfg:
            frozen=step<=self.cfg['freeze_steps']
            model.material_encoder.requires_grad_(not frozen)
            optimizer.param_groups[1]['lr']=optimizer.param_groups[0]['lr']*self.cfg['encoder_lr_ratio']

    def auxiliary(self,model,step,loss,parts):
        c=self.cfg
        if c and c['metric_weight'] and step>c['freeze_steps'] and step%c['metric_interval']==0:
            ids=self.pairs[torch.randint(len(self.pairs),(16,),device=self.device)].flatten()
            z=model.material_encoder(self.raw[ids])
            metric,gap=metric_loss(z,self.indices)
            anchor=(z-self.anchor[ids]).square().mean()
            loss=loss+c['metric_weight']*(metric+.1*anchor)
            parts.update(response_triplet=metric.detach(),response_gap=gap.detach(),encoder_drift=anchor.detach())
        if self.correction and step%self.correction['interval']==0:
            ix=torch.randint(len(self.length),(self.correction['batch_size'],),device=self.device)
            value,_=model.loss(self.correct_obs[ix],self.correct_actions[ix],
                None,self.stats['action_active'],verified_steps=self.length[ix])
            loss=loss+self.correction['weight']*value
            parts['verified_prefix_loss']=value.detach()
        return loss
