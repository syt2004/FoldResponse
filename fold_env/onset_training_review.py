"""Fixed per-joint motion-onset panels for serial in-loop offline reviews."""
import numpy as np
import torch
from fold_env.diffusion_data import finger_motion_states,FINGER_ONSET_DEFINITION
from fold_env.offline_training_review import action_errors,summarize_errors,hand_transition_counts,summarize_transition_counts


def onset_indices(data):
    result={};offsets={'train':0,'valid':0}
    for rec in data.records:
        split=rec['split'];offset=offsets[split]
        current=rec['observations'][:,data.control_offset:data.control_offset+76]
        states=finger_motion_states(rec['commands'],current)
        for op,(lo,hi) in enumerate(rec['boundaries']):
            for tag,state in zip(('grasp_onset','release_onset'),states):
                active=state[lo:hi];previous=np.r_[np.zeros((1,2),bool),active[:-1]]
                centers=np.flatnonzero(np.any(active&~previous,axis=1))+lo
                for i,t in enumerate(centers):
                    result.setdefault(split,[]).append(dict(lo=lo+offset,hi=hi+offset,t=int(t)+offset,
                        tag=tag,first=i==0,work=rec['task'],episode=rec['name'],operation=op))
        offsets[split]+=rec['rows']
    return result


class FrozenOnsetPanel:
    def __init__(self,data,fast_data):
        if data.action_representation!='absolute':raise ValueError('Onset review requires absolute commands')
        self.data,self.fast,self.indices=data,fast_data,onset_indices(data)

    @torch.no_grad()
    def evaluate(self,model,stats,execute_steps):
        device=self.fast.buffers['train']['obs'].device
        result=dict(definition=FINGER_ONSET_DEFINITION,
            scope='Teacher-state generated actions at actual joint-motion beginnings; not physical successes.',splits={})
        for split,items in self.indices.items():
            buffer=self.fast.buffers[split];errors=[];events=[]
            generator=torch.Generator(device=device).manual_seed(712498)
            for begin in range(0,len(items),128):
                batch=items[begin:begin+128]
                bounds=torch.tensor([[m['lo'],m['hi'],m['t']] for m in batch],device=device)
                lo,hi,t=bounds.unbind(-1)
                history=torch.maximum(t[:,None]+self.fast.history_offsets,lo[:,None])
                future=torch.minimum(t[:,None]+torch.arange(self.data.horizon,device=device),hi[:,None]-1)
                x,y=buffer['obs'][history],buffer['commands'][future]
                pred,_=model.predict(x,generator,stats['action_active'])
                e=action_errors(pred,y,stats,execute_steps)
                delta=((pred-y)*stats['action_scale']*stats['action_active']).abs()*180/torch.pi
                joints=list(range(16,38))+list(range(54,76))
                e['executed_joint_max_error_degrees']=delta[:,:execute_steps,joints].amax((1,2)).cpu().numpy()
                event=hand_transition_counts(pred,y,stats)
                co=self.data.control_offset
                current=x[:,-1,co:co+76]*stats['obs_std'][co:co+76]+stats['obs_mean'][co:co+76]
                scale=stats['action_scale']*stats['action_active']
                planned=pred[:,-1]*scale+stats['action_mean'];target=y[:,-1]*scale+stats['action_mean']
                peak=lambda z:z.reshape(len(z),2,38)[...,16:].abs().amax(-1)*180/torch.pi
                release=(peak(current)>45)&(peak(target)<5)
                event['observed_release_target_hands']=release.sum(-1).cpu().numpy()
                event['observed_release_end_open_hands']=(release&(peak(planned)<5)).sum(-1).cpu().numpy()
                now_joints=current.reshape(len(current),2,38)[...,16:].abs()
                target_joints=(y[:,:execute_steps]*scale+stats['action_mean']).reshape(len(y),execute_steps,2,38)[...,16:].abs()
                planned_joints=(pred[:,:execute_steps]*scale+stats['action_mean']).reshape(len(y),execute_steps,2,38)[...,16:].abs()
                desired_opening=(now_joints[:,None]-target_joints).amax((1,3))>torch.pi/180
                predicted_opening=(now_joints[:,None]-planned_joints).amax((1,3))>torch.pi/180
                event['observed_release_initial_motion_targets']=(release&desired_opening).sum(-1).cpu().numpy()
                event['observed_release_initial_motion_hits']=(release&desired_opening&predicted_opening).sum(-1).cpu().numpy()
                grasp=(peak(current)<5)&(peak(target)>45)
                event['observed_grasp_target_hands']=grasp.sum(-1).cpu().numpy()
                event['observed_grasp_end_closed_hands']=(grasp&(peak(planned)>45)).sum(-1).cpu().numpy()
                errors.append(e);events.append(event)
            ev={k:np.concatenate([e[k] for e in errors]) for k in errors[0]}
            hv={k:np.concatenate([e[k] for e in events]) for k in events[0]}
            output={}
            for tag,first in [('grasp_onset',False),('release_onset',False),('first_release_per_operation',True)]:
                source='release_onset' if first else tag
                mask=np.array([m['tag']==source and (not first or m['first']) for m in items])
                labels=[m['work'] for m,keep in zip(items,mask) if keep]
                if labels:
                    output[tag]=dict(errors=summarize_errors([{k:v[mask] for k,v in ev.items()}],labels),
                        transitions=summarize_transition_counts([{k:v[mask] for k,v in hv.items()}],labels))
            result['splits'][split]=output
        return result
