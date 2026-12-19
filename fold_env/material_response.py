"""Fold-local state encoder and training-only command-conditioned point flow predictor."""
import torch
from torch import nn
import torch.nn.functional as F


def slices(shapes):
    result={}
    offset=0
    for k,n in sorted(shapes.items()):
        result[k]=slice(offset,offset+n)
        offset+=n
    return result


class MaterialEncoder(nn.Module):
    """Only current/past measurements. No task, clock, predicted plan or future inputs."""
    width=64

    def __init__(self,shapes):
        super().__init__()
        self.layout=slices(shapes)
        self.n=shapes['material_uv']//2
        if shapes['goal']!=8+6*self.n or shapes['paper']!=8*self.n:
            raise ValueError('Missing material correspondences')
        self.point=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU())
        self.hand=nn.Sequential(nn.Linear(5*(76+4),96),nn.SiLU(),nn.Linear(96,48))
        self.fuse=nn.Sequential(nn.Linear(48+48+4,96),nn.SiLU(),nn.Linear(96,self.width),nn.LayerNorm(self.width))

    def encode(self,raw):
        s=self.layout
        g=raw[:,-1,s['goal']]
        p=raw[:,-1,s['paper']].reshape(len(raw),self.n,8)
        x,v=p[...,:3],p[...,3:6]
        uv=raw[:,-1,s['material_uv']].reshape(len(raw),self.n,2)
        role=g[:,8:8+3*self.n].reshape(len(raw),3,self.n).transpose(1,2)
        goal=g[:,8+3*self.n:].reshape(len(raw),self.n,3)
        release=raw[:,-1,s['constraint_release']].reshape(len(raw),self.n,4)[...,:1]
        point=torch.cat([uv*5,x*5,(v*10).clamp(-3,3),goal*5,role[...,:2],
                         (role[...,2:3]/8).clamp(-2,2),release,x[...,0:1].abs()*5],-1)
        features=self.point(point)
        regions=role[...,:2].transpose(1,2)
        pooled=(regions/regions.sum(-1,keepdim=True).clamp_min(1))@features
        commands=raw[:,:,s['control_targets']]
        grasp=raw[:,:,s['grasp_assist']]
        hand=self.hand(torch.cat([commands,grasp],-1).flatten(1))
        z=self.fuse(torch.cat([pooled.flatten(1),hand,g[:,:4]],-1))
        return z,features,x,role,commands[:,-1],grasp[:,-1,::2]

    def forward(self,raw):
        return self.encode(raw)[0]


class ResponseWorld(nn.Module):
    """Predict a short sequence of outcomes at candidate waypoint boundaries."""
    def __init__(self,shapes):
        super().__init__()
        self.encoder=MaterialEncoder(shapes)
        self.action=nn.Sequential(nn.Linear(76+4,64),nn.SiLU(),nn.Linear(64,48))
        self.sequence=nn.GRU(48,64,batch_first=True)
        self.output=nn.Sequential(nn.Linear(64+48+2,96),nn.SiLU(),nn.Linear(96,2+1+4*32))
        scale=torch.ones(2,38)
        scale[:, :16]=5
        scale[:,[3,7,11]]=25
        self.register_buffer('scale',scale.flatten())

    def forward(self,raw,commands):
        # [start, candidate, waypoint, channel]. No post-controller data enters this path.
        z,feat,x,role,q,grip=self.encoder.encode(raw)
        b,k,h,_=commands.shape
        delta=((commands-q[:,None,None])*self.scale).clamp(-5,5)
        fingers=commands.reshape(b,k,h,2,38)[...,16:]
        old=q.reshape(b,1,1,2,38)[...,16:]
        closing=torch.cat([fingers.abs().amax(-1),(fingers.abs()-old.abs()).mean(-1)],-1)
        action=self.action(torch.cat([delta,closing],-1))
        hidden=self.sequence(action.flatten(0,1),z.repeat_interleave(k,dim=0)[None].contiguous())[0]
        decoded=self.output(torch.cat([hidden.reshape(b,k,h,-1),action,
                                      grip[:,None,None].expand(-1,k,h,-1)],-1))
        contact=decoded[...,:2]
        # Low-rank point decoder, including local hinge lever arms and material role.
        moving=role[...,:1]
        basis=torch.cat([feat,moving,role[...,1:2],x*5,moving*x*5],-1)
        coeff=decoded[...,3:].reshape(b,k*h*4,32)
        dense=(coeff@basis.transpose(1,2)).reshape(b,k,h,4,-1).transpose(-2,-1)
        flow=dense[...,:3]*.02
        log_scale=(dense[...,3]+decoded[...,2,None]).clamp(-4,2)
        return dict(flow=flow,contact=contact,log_scale=log_scale,z=z)


def response_distance(raw,flow,contact,layout):
    """Measure response relative to hold in comparable fold-local material regions."""
    n=flow.shape[-2]
    x=raw[:,-1,layout['paper']].reshape(-1,n,8)[...,:3]
    role=raw[:,-1,layout['goal']][:,8:8+2*n].reshape(-1,2,n)
    # Split along the crease and radially. Compare only occupied bins.
    radial=x[...,0].abs()
    far=(radial>radial.mean(1,keepdim=True)).long()
    side=(x[...,2]>=0).long()
    cells=F.one_hot(2*far+side,4).float()
    weights=(role[:,:,:,None]*cells[:,None]).transpose(-1,-2).flatten(1,2)
    valid=weights.sum(-1)>2
    weights=weights/weights.sum(-1,keepdim=True).clamp_min(1)
    relative=(flow[:,1:,-1]-flow[:,:1,-1])/.02
    relative=relative.clamp(-4,4)
    signature=torch.einsum('bin,bknj->bikj',weights,relative).flatten(2)
    mask=(valid[:,None]&valid[None]).float()
    diff=torch.cdist(signature.transpose(0,1),signature.transpose(0,1)).permute(1,2,0)
    motion=(diff*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    events=(contact[:,1:]-contact[:,:1]).flatten(1)
    distance=motion+torch.cdist(events,events)/3
    active=(signature.abs().amax((1,2))>.02)|(events.abs().amax(1)>0)
    return distance,(mask.sum(-1)>0)&active[:,None]&active[None]


def triplets(distance,valid,works,pose=None):
    """Cross-work response neighbors. Use no self, same-work or tied comparisons."""
    ok=valid & (works[:,None]!=works[None])
    near=distance.masked_fill(~ok,torch.inf).argmin(1)
    i=torch.arange(len(near),device=works.device)
    if pose is None:
        far=distance.masked_fill(~ok,-torch.inf).argmax(1)
    else:
        # Comparably posed grasp, but different measured response under the same probes.
        eligible=ok & (distance>distance[i,near,None]+.4)
        far=torch.cdist(pose,pose).masked_fill(~eligible,torch.inf).argmin(1)
        ok=eligible
    keep=ok.any(1)&(distance[i,far]>distance[i,near]+.4)
    return torch.stack([i[keep],near[keep],far[keep]],1)


def metric_loss(z,indices):
    z=F.normalize(z,dim=-1)
    a,pos,neg=z[indices].unbind(1)
    gap=(a*(pos-neg)).sum(1)
    return F.relu(.25-gap).mean(),gap.mean()


def world_losses(pred,flow,grasp,moving):
    err=(pred['flow']-flow)/.02
    log=pred['log_scale']
    importance=1+3*moving[:,None,None]+3*(flow.norm(dim=-1)>.002).float()
    nll=(err.abs().mean(-1)*torch.exp(-log)+log)
    point=((nll*.05+err.abs().mean(-1))*importance).sum()/importance.sum()
    relative=(err[:,1:]-err[:,:1]).abs().mean()
    contact=F.binary_cross_entropy_with_logits(pred['contact'],grasp)
    return dict(point=point,relative=relative,contact=contact)
