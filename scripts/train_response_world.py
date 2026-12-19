"""Train a small material world model and run paired action/representation controls."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fold_env.response_scene import OUTPUT
from fold_env.response_data import load_branches,summary
from fold_env.material_response import ResponseWorld,response_distance,triplets,metric_loss,world_losses,slices


def batch(records,shapes,device):
    fields=['state','commands','flow','contact','moving']
    data={k:torch.as_tensor(np.stack([r[k] for r in records]),dtype=torch.float32,device=device) for k in fields}
    works=sorted({r['meta']['task'] for r in records})
    w=torch.tensor([works.index(r['meta']['task']) for r in records],device=device)
    dist,valid=response_distance(data['state'],data['flow'],data['contact'],slices(shapes))
    data['pairs']=triplets(dist,valid,w)
    return data


def gallery(train,valid,shapes):
    """Use held-out queries against training keys, not pairs within one diagnostic work."""
    n=len(valid['state'])
    state,flow,contact=[torch.cat([valid[k],train[k]]) for k in ('state','flow','contact')]
    dist,ok=response_distance(state,flow,contact,slices(shapes))
    mask=ok[:n,n:]
    dist=dist[:n,n:]
    near=dist.masked_fill(~mask,torch.inf).argmin(1)
    far=dist.masked_fill(~mask,-torch.inf).argmax(1)
    i=torch.arange(n,device=state.device)
    valid['keys']=train['state']
    valid['pairs']=torch.stack([i,near+n,far+n],1)[mask.any(1)&(dist[i,far]>dist[i,near]+.4)]
    valid['dist']=dist
    valid['mask']=mask


@torch.no_grad()
def evaluate(model,d):
    model.eval()
    flow=d['flow']
    moving=d['moving'][:,None,None]
    contact=d['contact']
    pred=model(d['state'],d['commands'])
    # Average all non-identity shifts. Keep the reference hold fixed for relative effects.
    ids=torch.arange(flow.shape[1],device=flow.device)
    perms=[torch.cat([ids[:1],ids[1:].roll(i)]) for i in range(1,len(ids)-1)]
    hold=flow[:,:1]
    mask=moving.expand_as(flow[...,0])
    def motion(x):
        return (x.norm(dim=-1)*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    def mm(x):
        return float(motion(x-flow).mean()*1000)
    def contact_error(x):
        return float((x-contact).abs().mean())
    def meanerr(x):
        return float((x.abs().mean()))
    def ranking(x):
        true=motion(flow-hold)[:,1:,-1]
        estimated=motion(x-x[:,:1])[:,1:,-1]
        diff=true[:,:,None]-true[:,None,:]
        de=estimated[:,:,None]-estimated[:,None,:]
        keep=diff>.002
        return float((de[keep]>0).float().mean()) if keep.any() else 0.
    z=pred['z']
    extra={}
    if 'keys' in d:
        keys=model.encoder(d['keys'])
        sim=F.normalize(z,dim=-1)@F.normalize(keys,dim=-1).T
        comparable=d['mask']
        top=sim.masked_fill(~comparable,-torch.inf).argmax(1)
        dist=d['dist']
        hit=dist.gather(1,top[:,None]).flatten()
        keep=comparable.any(1)
        extra['retrieval_error']=float(hit[keep].mean())
        extra['random_retrieval_error']=float(((dist*comparable).sum(-1)/comparable.sum(-1).clamp_min(1))[keep].mean())
        z=torch.cat([z,keys])
    a,b,c=F.normalize(z,dim=-1)[d['pairs']].unbind(1)
    gap=(a*(b-c)).sum(-1)
    p=pred['flow']
    gr=pred['contact'].sigmoid()
    different=contact.amax(1,keepdim=True)!=contact.amin(1,keepdim=True)
    def balanced(prob):
        values=prob[different.expand_as(prob)]>.5
        labels=contact[different.expand_as(prob)]>.5
        if not labels.any() or labels.all():
            return 0.
        return float((values[labels].float().mean()+(~values[~labels]).float().mean())/2)
    fixed=1-mask
    return dict(moving_mm=mm(p),zero_mm=mm(torch.zeros_like(p)),hold_mm=mm(hold),
        shuffled_mm=float(np.mean([mm(p[:,perm]) for perm in perms])),
        candidate_mean_mm=mm(p.mean(1,keepdim=True)),
        relative_mm=float(1000*motion(p-p[:,:1]-flow+hold).mean()),
        fixed_mm=float(1000*((p-flow).norm(dim=-1)*fixed).sum()/fixed.sum().clamp_min(1)),
        contact_mae=contact_error(gr),shuffled_contact_mae=float(np.mean([contact_error(gr[:,i]) for i in perms])),
        contact_balanced=balanced(gr),shuffled_contact_balanced=float(np.mean([balanced(gr[:,i]) for i in perms])),
        rank=ranking(p),shuffled_rank=float(np.mean([ranking(p[:,i]) for i in perms])),
        triplet_accuracy=float((gap>0).float().mean()),response_gap=float(gap.mean()),
        triples=len(gap),uncertainty_mm=meanerr(pred['log_scale'].exp())*20,**extra)


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=OUTPUT/'branches')
    parser.add_argument('--out',type=Path,default=OUTPUT/'world')
    parser.add_argument('--steps',type=int,default=1600)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--seed',type=int,default=4047)
    parser.add_argument('--plain',action='store_true',help='Predict absolute future only, with identical data/architecture.')
    parser.add_argument('--state-only',action='store_true',help='Use current hand commands for all future inputs.')
    parser.add_argument('--no-metric',action='store_true',help='Ablate only the cross-work response objective.')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(.20)
        torch.set_float32_matmul_precision('high')
    train,valid,dups,shapes=load_branches(args.data)
    audit={'train':summary(train),'diagnostic':summary(valid),'excluded_overlaps':dups}
    print(json.dumps(audit),flush=True)
    if not args.smoke:
        for s in [audit['train'],audit['diagnostic']]:
            if min(s['capture_contrasts'],s['release_contrasts'],s['motion_contrasts_over_2mm'],s['repeated_exact'])<1:
                raise ValueError('More independent data needed before fitting')
    tr=batch(train,shapes,args.device)
    va=batch(valid,shapes,args.device)
    gallery(tr,va,shapes)
    if not len(tr['pairs']) or not len(va['pairs']):
        raise RuntimeError('No comparable independent cross-work pairs')
    if args.state_only:
        for d in (tr,va):
            d['commands']=d['state'][:,-1,None,None,slices(shapes)['control_targets']].expand_as(d['commands'])
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    if (out/'metrics.jsonl').exists():
        raise FileExistsError('Refusing to overwrite an existing world model run')
    split={'train':[r['name'] for r in train],'diagnostic':[r['name'] for r in valid]}
    (out/'data.json').write_text(json.dumps(dict(audit=audit,split=split,seed=args.seed,plain=args.plain,
        no_metric=args.no_metric,state_only=args.state_only),indent=2))
    model=ResponseWorld(shapes).to(args.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.0001)
    start=time.monotonic()
    best=float('inf')
    def review(step,loss=None):
        nonlocal best
        m=evaluate(model,va)
        record=dict(step=step,training_loss=float(loss) if loss is not None else None,
            seconds=round(time.monotonic()-start,2),**m)
        print(json.dumps(record),flush=True)
        with (out/'metrics.jsonl').open('a') as f:
            print(json.dumps(record),file=f)
        score=m['moving_mm']+m['relative_mm']+2*m['contact_mae']+1-m['rank']
        if step and score<best:
            best=score
            effective=(m['rank']>max(.6,m['shuffled_rank']) and m['contact_balanced']>.65 and
                       m['moving_mm']<m['shuffled_mm'] and m['moving_mm']<m['zero_mm'] and
                       m['contact_mae']<m['shuffled_contact_mae'])
            result=dict(record,action_effective=effective,plain=args.plain,no_metric=args.no_metric,state_only=args.state_only)
            (out/'best.json').write_text(json.dumps(result,indent=2))
            torch.save(dict(model=model.state_dict(),shapes=shapes,metrics=result,split=split),out/'world.pt')
            torch.save(dict(encoder=model.encoder.state_dict(),shapes=shapes,metrics=result,split=split),out/'encoder.pt')
        model.train()
    review(0)
    for step in range(1,args.steps+1):
        ix=torch.randint(len(train),(min(len(train),24),),device=args.device)
        pred=model(tr['state'][ix],tr['commands'][ix])
        losses=world_losses(pred,tr['flow'][ix],tr['contact'][ix],tr['moving'][ix])
        loss=losses['point']+.6*losses['contact']
        ids=tr['pairs'][torch.randint(len(tr['pairs']),(16,),device=args.device)]
        if not args.plain:
            loss=loss+.6*losses['relative']
        if not args.plain and not args.no_metric:
            z=model.encoder(tr['state'][ids.flatten()])
            metric,_=metric_loss(z,torch.arange(len(z),device=args.device).reshape(-1,3))
            loss=loss+.2*metric
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step in (1,25,50,args.steps) or step%100==0:
            review(step,loss.detach())
    print('finished',out,flush=True)


if __name__=='__main__':
    if '--controls' in sys.argv:
        common=[arg for arg in sys.argv[1:] if arg!='--controls']
        for name,flags in [('world',[]),('world_no_metric',['--no-metric']),
                           ('world_plain',['--plain']),('world_state',['--state-only'])]:
            main(common+['--out',str(OUTPUT/name)]+flags)
    else:
        main()
