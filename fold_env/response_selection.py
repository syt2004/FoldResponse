"""Training-only candidate generation and outcome scoring for short corrections."""
import numpy as np
import torch

H=6
RIGHT=np.arange(54,76)
XYZ=np.array([41,45,49])


@torch.no_grad()
def propose(model,stats,raw,seed,n=3):
    """Each sample has the deployed noise-averaging budget. First is the baseline."""
    device=stats['obs_mean'].device
    x=torch.as_tensor(raw,dtype=torch.float32,device=device)
    x=((x-stats['obs_mean'])/stats['obs_std']).clamp(-10,10)
    generator=torch.Generator(device=device).manual_seed(seed)
    q,_=model.predict(x[None].expand(n,-1,-1),generator,action_active=stats['action_active'])
    q=q[:,:H]*stats['action_scale']*stats['action_active']+stats['action_mean']
    return q.cpu().numpy()


def options(sample,current,cal,release):
    """Perturb policy proposals in the local crease frame, without teacher actions."""
    q=sample[0]
    names=['sample_'+str(j) for j in range(len(sample))]
    commands=list(sample)
    advance=q.copy()
    advance[:,RIGHT]=q[np.minimum(np.arange(H)+2,H-1)][:,RIGHT]
    delay=q.copy()
    delay[:,RIGHT]=np.concatenate([np.tile(current[RIGHT],(2,1)),q[:-2,RIGHT]])
    commands.extend([advance,delay])
    names.extend(['early','late'])
    grip=q.copy()
    fingers=54+np.array(cal['joint_indices'])
    goal=np.zeros(len(fingers)) if release else np.array(cal['closed_joint_radians']['right'])
    alpha=np.linspace(.15,.85,H)[:,None]
    grip[:,fingers]=q[:,fingers]*(1-alpha)+goal*alpha
    commands.append(grip)
    names.append('release' if release else 'reinforce')
    for name,direction in [('lift',[0,.015,0]),('in',[-.012,0,0]),('out',[.012,0,0])]:
        v=q.copy()
        v[:,XYZ]+=np.linspace(0,1,H)[:,None]*direction
        commands.append(v)
        names.append(name)
    return names,np.stack(commands)


class Outcome:
    """Same units for predicted and measured outcomes. Never score on future labels."""
    def __init__(self,state,layout):
        self.xyz=state[-1,layout['paper']].reshape(-1,8)[:,:3]
        n=len(self.xyz)
        goal=state[-1,layout['goal']]
        self.moving=goal[8:8+n]>.5
        self.fixed=goal[8+n:8+2*n]>.5
        self.target=goal[-3*n:].reshape(n,3)
        self.current=state[-1,layout['control_targets']]
        self.held=bool(state[-1,layout['grasp_assist']][2]>.5)
        if not self.moving.any():
            raise ValueError('No moving panel')
        self.start=self.distance(self.xyz)
        self.release=bool(self.start<.035 and self.held)

    def distance(self,p):
        return np.linalg.norm((p-self.target)[...,self.moving,:],axis=-1).mean(-1)

    def score(self,points,grasp,commands,uncertainty=0):
        progress=(self.start-self.distance(points[...,-1,:,:]))*1000
        displacement=points[...,-1,:,:]-self.xyz
        drift=np.linalg.norm(displacement[...,self.fixed,:],axis=-1).mean(-1)*1000 if self.fixed.any() else 0.
        hold=grasp[...,-2:,1].mean(axis=-1)
        if self.release:
            open_palm=np.abs(commands[...,-1,54:]).max(-1)<.12
            reward=6*(1-hold)+2*open_palm
        else:
            reward=(6 if self.held else 10)*hold
        return progress-.7*drift+reward-.15*uncertainty

    @torch.no_grad()
    def rank(self,world,state,commands):
        device=next(world.parameters()).device
        d=world(torch.as_tensor(state[None],device=device),torch.as_tensor(commands[None],device=device))
        points=d['flow'][0].cpu().numpy()+self.xyz
        grip=d['contact'][0].sigmoid().cpu().numpy()
        uncertainty=20*d['log_scale'][0,:,-1].exp().mean(-1).cpu().numpy()
        return self.score(points,grip,commands,uncertainty)

    def actual(self,result,cmd):
        contact=result['contact'][result['ends']-1]
        points=result['points']
        score=self.score(points,contact,cmd)
        progress=float((self.start-self.distance(points[-1]))*1000)
        valid=bool(np.isfinite(score) and np.isfinite(result['actions']).all()
            and np.max(np.diff(np.r_[0,result['ends']]))<150
            and (self.release or not self.held or contact[-1,1]))
        return dict(score=float(score),valid=valid,progress_mm=progress,
                    grip=bool(contact[-1,1]),ticks=int(result['ends'][-1]))
