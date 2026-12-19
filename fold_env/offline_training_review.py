"""Offline action diagnostics and a resumable plateau controller.

These measurements never establish physical success or unseen-work mastery.
"""
import math
import numpy as np
import torch


def action_errors(predicted, target, stats, execute_steps):
    """Per-window errors after denormalizing the same absolute action units."""
    scale=stats['action_scale']*stats['action_active']
    p=predicted*scale+stats['action_mean'];q=target*scale+stats['action_mean']
    result={}
    for name,end in [('executed',execute_steps),('horizon',p.shape[1])]:
        pp=p[:,:end].reshape(len(p),end,2,38)
        qq=q[:,:end].reshape(len(q),end,2,38)
        position=(pp[...,[3,7,11]]-qq[...,[3,7,11]]).norm(dim=-1)
        joint=(pp[...,16:]-qq[...,16:]).abs()*180/math.pi
        def rotation(x):
            matrix=x[...,:16].reshape(*x.shape[:-1],4,4)[...,:3,:3]
            u,_,vh=torch.linalg.svd(matrix)
            sign=torch.ones_like(u[...,0,:]);sign[...,-1]=torch.linalg.det(u@vh)
            return (u*sign.unsqueeze(-2))@vh
        rp,rq=rotation(pp),rotation(qq)
        cosine=((rp.transpose(-1,-2)@rq).diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2
        angle=cosine.clamp(-1,1).acos()*180/math.pi
        def phase(x):
            peak=x[...,16:].abs().amax(-1)*180/math.pi
            return torch.where(peak<5,0,torch.where(peak>45,2,1))
        result[name+'_wrist_position_cm']=position.mean((1,2))*100
        result[name+'_wrist_rotation_degrees']=angle.mean((1,2))
        result[name+'_joint_mae_degrees']=joint.mean((1,2,3))
        result[name+'_hand_phase_agreement']=(phase(pp)==phase(qq)).float().mean((1,2))
    return {k:v.detach().cpu().numpy() for k,v in result.items()}


def summarize_errors(parts,works):
    values={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    labels=np.asarray(works)
    def subset(mask):
        return dict(windows=int(mask.sum()),**{k:dict(mean=float(v[mask].mean()),
                    p95=float(np.quantile(v[mask],.95))) for k,v in values.items()})
    return dict(overall=subset(np.ones(len(labels),bool)),
                per_work={w:subset(labels==w) for w in sorted(set(works))})


def hand_transition_counts(predicted,target,stats,tolerance_steps=4):
    """Count closing/full-opening events, avoiding inflated static-pose accuracy.

    Targets define whether an event is present; no-event windows do not enter
    recall. A predicted crossing must occur within the diagnostic tolerance.
    Counts are per window, for later per-work aggregation, not success gates.
    """
    scale=stats['action_scale']*stats['action_active']
    p=(predicted*scale+stats['action_mean']).reshape(len(predicted),predicted.shape[1],2,38)
    q=(target*scale+stats['action_mean']).reshape_as(p)
    pp=p[...,16:].abs().amax(-1)*180/math.pi
    qq=q[...,16:].abs().amax(-1)*180/math.pi
    result={}
    for name,pstate,qstate in [('closing',pp>45,qq>45),('full_opening',pp<5,qq<5)]:
        pevent=pstate[:,1:]&~pstate[:,:-1];qevent=qstate[:,1:]&~qstate[:,:-1]
        present=qevent.any(1);detected=pevent.any(1)
        lag=(pevent.long().argmax(1)-qevent.long().argmax(1)).abs()
        matched=present&detected&(lag<=tolerance_steps)
        result[name+'_target_events']=present.sum(1)
        result[name+'_matched_events']=matched.sum(1)
        result[name+'_missing_crossings']=(present&~detected).sum(1)
        result[name+'_extra_crossings']=(~present&detected).sum(1)
        if name=='full_opening':
            end_open=present&qstate[:,-1]
            result['release_windows_ending_open']=end_open.sum(1)
            for degrees in (5,10,20):
                result[f'release_end_within_{degrees}deg']=(end_open&(pp[:,-1]<degrees)).sum(1)
    return {k:v.detach().cpu().numpy() for k,v in result.items()}


def summarize_transition_counts(parts,works):
    values={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    labels=np.asarray(works)
    def subset(mask):
        counts={k:int(v[mask].sum()) for k,v in values.items()}
        for event in ('closing','full_opening'):
            count=counts[event+'_target_events']
            counts[event+'_timely_recall']=(counts[event+'_matched_events']/count if count else None)
        return dict(windows=int(mask.sum()),**counts)
    return dict(overall=subset(np.ones(len(labels),bool)),
                per_work={w:subset(labels==w) for w in sorted(set(works))})


class PlateauReview:
    """Adapt LR, then stop for review; never label a plateau as task success."""
    def __init__(self,config,learning_rate,state=None):
        self.config=dict(config)
        self.state=dict(state) if state else dict(best_score=None,best_step=None,
            bad_reviews=0,reductions=0,learning_rate=learning_rate,training_seconds=0.,reviews=0)
        self.state.setdefault('plateau_best_score',self.state['best_score'])

    def observe(self,step,score,training_seconds,progress_score=None):
        s=self.state;s['training_seconds']=training_seconds;s['reviews']+=1
        if not math.isfinite(score):return 'nonfinite_review',False
        if progress_score is not None and not math.isfinite(progress_score):return 'nonfinite_review',False
        improved=s['best_score'] is None or score<s['best_score']*(1-self.config['relative_improvement'])
        if improved:s.update(best_score=score,best_step=step)
        # An intervention can recover toward the historical best without yet
        # beating it. Measure plateau patience within that stage, while keeping
        # the historical best for checkpoint promotion.
        stage_improved=(s['plateau_best_score'] is None or
            score<s['plateau_best_score']*(1-self.config['relative_improvement']))
        if stage_improved:s['plateau_best_score']=score
        progress_improved=False
        if progress_score is not None:
            best=s.get('progress_best_score')
            progress_improved=best is None or progress_score<best*(1-self.config['relative_improvement'])
            if progress_improved:s.update(progress_best_score=progress_score,progress_best_step=step)
        if stage_improved or progress_improved:s['bad_reviews']=0
        else:s['bad_reviews']+=1
        if s['bad_reviews']<self.config['patience_reviews']:return 'continue',improved
        if s['learning_rate']>self.config['minimum_learning_rate']*1.001:
            s['learning_rate']=max(self.config['minimum_learning_rate'],s['learning_rate']*self.config['factor'])
            s['reductions']+=1;s['bad_reviews']=0
            return 'reduce_learning_rate',improved
        if training_seconds>=self.config['minimum_training_seconds']:
            return 'offline_plateau_review_required',improved
        return 'continue',improved
