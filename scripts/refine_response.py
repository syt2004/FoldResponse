"""Training-only local policy rollouts, world ranking, matched simulation and recovery tests."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.audit_response_policy import load
from scripts.response_branches import operation_sources,execute,DIAGNOSTIC
from fold_env.response_scene import CACHE,OUTPUT,REFERENCE,ROOT,hands
from fold_env.response_data import load_branches
from fold_env.material_response import ResponseWorld,slices
from fold_env.response_selection import H,options,Outcome,propose
from fold_env.response_calibration import calibrated_scores
from fold_env.hand_paper_screen import screen_frame
from fold_env.scene_layout import HAND_FLOOR_HEIGHT_M


def screen(scene,commands):
    fork=scene.fork()
    checks=[]
    for j,cmd in enumerate(commands):
        fork.advance(cmd)
        if j not in (1,3,5):
            continue
        raw=fork.env.last_obs
        poses={s:p[None] for s,p in zip(('left','right'),raw['hand_transforms'])}
        result=screen_frame(0,[fork.dt*fork.env.steps],poses,[None,raw['paper_positions']],
            fork.env.c['paper_faces'],hands(),HAND_FLOOR_HEIGHT_M)
        bodies=result['crossings']
        checks.append(dict(waypoint=j+1,clearance=min(result['minimum_hand_floor_clearance_m'].values()),
            bodies=len(bodies),pairs=sum(b['triangle_pairs'] for b in bodies)))
    return checks


def run_one(source,model,stats,wm,cal,seed,diag,layout,repeat=None,probe=False,scorer=None):
    # Only the initial scene is seeded from the training source. Move under the new
    # policy and reobserve before generating any correction.
    scene=source.fork()
    warm=propose(model,stats,scene.state(),seed,n=1)[0,:2] if repeat is None else repeat['warm']
    for q in warm:
        scene.advance(q)
    state=scene.state()
    if repeat is not None and not np.allclose(state,repeat['state'],atol=1e-6):
        raise ValueError('Inconsistent recovery start')
    outcome=Outcome(state,layout)
    # Match the single deployed draw. Batched CUDA noise depends on tensor shape.
    original=propose(model,stats,state,seed+1,n=1)[0]
    if repeat is not None:
        result=execute(scene,original)
        return outcome.actual(result,original)
    plans=propose(model,stats,state,seed+2)
    plans[0]=original
    names,cmd=options(plans,outcome.current,cal,outcome.release)
    raw_scores=outcome.rank(wm,state,cmd)
    scores=calibrated_scores(outcome,cmd,raw_scores,scorer) if scorer else raw_scores
    order=np.argsort(-scores)
    top=int(order[0])
    alternatives=[int(i) for i in order if i!=0]
    tested=[0]+(alternatives if diag else [6,7,8] if probe else alternatives[:2])
    if top not in tested:
        tested.append(top)
    metrics={}
    traces={}
    for j in tested:
        traces[j]=execute(scene,cmd[j])
        metrics[j]=outcome.actual(traces[j],cmd[j])
    base=metrics[0]
    choice=max([0]+[i for i in tested if metrics[i]['valid']],key=lambda i:metrics[i]['score'])
    winner=metrics[choice]
    gain=winner['score']-base['score']
    # Only reinforce an actual additional capture, a release near completion,
    # or measured forward motion. Avoid rewarding longer, stationary holds.
    evidence=(not outcome.release and winner['grip'] and not base['grip']) or (
        outcome.release and base['grip'] and not winner['grip']) or (
        winner['progress_mm']>max(.75,base['progress_mm']+.5) and winner['grip'])
    useful=bool(evidence and gain>.75 and winner['progress_mm']>=min(-.5,base['progress_mm'])
                and winner['ticks']<=max(100,1.6*base['ticks']))
    checks=screen(scene,cmd[choice]) if useful else []
    clean=useful and all(x['clearance']>=0 and x['bodies']<=2 and x['pairs']<100 for x in checks)
    report=dict(seed=seed,names=names,predicted=scores.tolist(),uncalibrated=raw_scores.tolist(),original=base,top=top,
        top_gain=metrics[top]['score']-base['score'],best_tested=choice,gain=gain,measured=metrics,
        accepted=clean,checks=checks,start_mm=float(outcome.start*1000),held=outcome.held,
        release=outcome.release,simulated_ticks=sum(r['ticks'] for r in metrics.values()))
    data=dict(state=state,warm=warm,original=cmd[0],commands=cmd[choice],candidates=cmd)
    if probe:
        data['tested']=np.asarray(tested)
        for key in ['points','ends']:
            data['probe_'+key]=np.stack([traces[j][key] for j in tested])
        data['probe_contact']=np.stack([traces[j]['contact'][traces[j]['ends']-1] for j in tested])
    for tag,j in [('original',0),('selected',choice)]:
        for field,value in traces[j].items():
            data[tag+'_'+field]=value
    return report,data


def summarize(folder,files,*,verbose=True):
    records=[]
    arrays=[]
    for file in files:
        with np.load(file,allow_pickle=False) as d:
            r=json.loads(str(d['report']))
            records.append(r)
            if r['accepted'] and r['split']=='train':
                arrays.append(dict(work=r['task'],split='train',verified=True,length=H,gain=r['gain'],
                    group=r['group'],episode=r['episode'],name=file.stem,state=d['state'],commands=d['commands']))
    report={}
    for split in ('train','diagnostic'):
        rows=[r for r in records if r['split']==split]
        if not rows:
            continue
        report[split]=dict(starts=len(rows),accepted=sum(x['accepted'] for x in rows),
            works=sorted({x['task'] for x in rows}),ticks=sum(x['simulated_ticks'] for x in rows),
            gain_at_top=float(np.mean([x['top_gain'] for x in rows])),
            gain_at_best_tested=float(np.mean([x['gain'] for x in rows])),
            random_tested_gain=float(np.mean([np.mean([v['score'] for v in x['measured'].values()])
                -x['original']['score'] for x in rows])),
            top_changed=sum(x['top']!=0 for x in rows),
            original_captures=sum(x['original']['grip'] for x in rows),
            top_captures=sum(x['measured'][str(x['top'])]['grip'] for x in rows))
        if split=='diagnostic':
            def verified(row,ids):
                best=max([row['original']['score']]+[row['measured'][str(j)]['score'] for j in ids
                        if row['measured'][str(j)]['valid']])
                return best-row['original']['score']
            top2=[]
            random2=[]
            worst2=[]
            for row in rows:
                ix=[j for j in np.argsort(-np.array(row['predicted'])) if j!=0]
                top2.append(verified(row,ix[:2]))
                worst2.append(verified(row,ix[-2:]))
                random2.append(np.mean([verified(row,pair) for pair in itertools.combinations(ix,2)]))
            report[split].update(verified_top2_mean=float(np.mean(top2)),
                verified_random2_mean=float(np.mean(random2)),verified_bottom2_mean=float(np.mean(worst2)),
                top2_beats_random2=sum(bool(t>r+1e-6) for t,r in zip(top2,random2)))
    if arrays:
        np.savez_compressed(folder/'corrections.npz',**{k:np.stack([x[k] for x in arrays]) for k in arrays[0]})
    (folder/'summary.json').write_text(json.dumps(report,indent=2))
    if verbose:
        print(json.dumps(report))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--folder',type=Path,default=OUTPUT/'selected')
    p.add_argument('--ops',nargs='+',type=int,default=[0,1,3])
    p.add_argument('--phases',nargs='+',default=['approach','pinch','hold','turn','move','release'])
    p.add_argument('--episodes',nargs='+')
    p.add_argument('--device',default='cuda')
    p.add_argument('--diagnostic-count',type=int,default=16)
    p.add_argument('--mid',action='store_true',help='Target movement and pressing states reached later in the same simulation')
    p.add_argument('--probe',action='store_true',help='Collect all local wrist directions for training-only dynamics calibration')
    p.add_argument('--scorer',type=Path)
    p.add_argument('--recovery',type=Path,help='Run only the new policy from existing identical local states')
    a=p.parse_args()
    if a.mid:
        a.phases=['early_fold','half_fold','press','finish']
    torch.set_num_threads(1)
    if a.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(.14)
    folder=a.folder
    (folder/'windows').mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    cfg=json.loads(REFERENCE.read_text())
    cal=json.loads((ROOT/cfg['contact_correction']['calibration']).read_text())
    model,stats,step=load(a.policy,a.device)
    if a.device.startswith('cuda'):
        model.frozen_samplers={}
    assert model.config['observation_offsets']==[-20,-10,-2,-1,0]
    ck=torch.load(OUTPUT/'world/world.pt',map_location='cpu',weights_only=False)
    if not ck['metrics']['action_effective']:
        raise RuntimeError('World model failed its action dependence checks')
    wm=ResponseWorld(ck['shapes']).to(a.device).eval()
    wm.load_state_dict(ck['model'])
    layout=slices(ck['shapes'])
    index=json.loads((CACHE/'index.json').read_text())
    train=[e for e in index['episodes'] if e['split']=='train']
    if a.episodes:
        train=[e for e in train if e['name'] in a.episodes]
        if set(a.episodes)!={e['name'] for e in train}:
            raise ValueError('Only training episodes allowed')
    else:
        train=list({e['task']:e for e in reversed(train)}.values())[::-1]
    contract=dict(step=step,digest=hashlib.sha256(a.policy.read_bytes()).hexdigest(),
        dataset=index['identity'],runtime=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        world=hashlib.sha256((OUTPUT/'world/world.pt').read_bytes()).hexdigest(),ops=a.ops,
        phases=a.phases,episodes=[e['name'] for e in train],diagnostic_count=a.diagnostic_count)
    if a.probe:
        contract['probe']=True
    scorer=None
    if a.scorer:
        scorer=json.loads(a.scorer.read_text())
        if contract['world']!=scorer['world'] or set(scorer['works'])&DIAGNOSTIC:
            raise ValueError('Invalid calibration source')
        contract['scorer']=hashlib.sha256(a.scorer.read_bytes()).hexdigest()
    cp=folder/'contract.json'
    if a.recovery:
        base=json.loads(cp.read_text())
        if any(contract[k]!=base[k] for k in contract if k not in ('step','digest')):
            raise ValueError('Different recovery input set')
    elif cp.exists() and json.loads(cp.read_text())!=contract:
        raise ValueError('Different selection run')
    else:
        cp.write_text(json.dumps(contract,indent=2))
    files=[]
    recovered=[]
    seen=set()
    _,reserved,_,_=load_branches(OUTPUT/'branches')
    reserved_names={r['name'] for r in reserved}
    diag_works=sorted({x['task'] for x in train}&DIAGNOSTIC)
    for e in sorted(train,key=lambda x:x['task'] not in DIAGNOSTIC):
        diag=e['task'] in DIAGNOSTIC
        diag_count=0
        if diag:
            limit,extra=divmod(a.diagnostic_count,len(diag_works))
            limit+=int(diag_works.index(e['task'])<extra)
        operations=[op for op in a.ops if (OUTPUT/'branches'/f"{e['name']}_{op:02d}_hold.npz").exists()]
        if diag:
            operations=[op for op in operations if any(
                name.startswith(f"{e['name']}_{op:02d}_") for name in reserved_names)]
        if not operations:
            continue
        for op,stream in operation_sources(e,operations,cfg,mid=a.mid):
            if diag and diag_count>=limit:
                break
            for scene,_,details in stream:
                phase=details['phase']
                name=f"{e['name']}_{op:02d}_{phase}"
                if diag and diag_count>=limit:
                    break
                if phase not in a.phases or (diag and not a.mid and name not in reserved_names):
                    continue
                if scene.goal.operation=='flip':
                    continue
                signature=scene.state()[-1].round(4).tobytes()
                if signature in seen:
                    continue
                seen.add(signature)
                diag_count+=int(diag)
                path=folder/'windows'/(name+'.npz')
                seed=int(hashlib.sha256(name.encode()).hexdigest()[:7],16)
                if a.recovery:
                    with np.load(path,allow_pickle=False) as data:
                        old=json.loads(str(data['report']))
                        if not (old['accepted'] or diag):
                            continue
                        actual=run_one(scene,model,stats,wm,cal,seed,diag,layout,data)
                        recovered.append(dict(name=name,split=old['split'],before=old['original'],
                                              after=actual,gain=actual['score']-old['original']['score']))
                    print(name,'recovered gain',round(recovered[-1]['gain'],3))
                    continue
                if not path.exists():
                    row,arrays=run_one(scene,model,stats,wm,cal,seed,diag,layout,probe=a.probe,scorer=scorer)
                    row.update(details,task=e['task'],episode=e['name'],group=e['prefix_group'],
                               split='diagnostic' if diag else 'train')
                    tmp=path.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp,report=json.dumps(row,allow_nan=False),**arrays)
                    tmp.replace(path)
                    print(name,'top',row['top'],'gain',round(row['gain'],2),'accepted',row['accepted'],
                          'elapsed',round(time.monotonic()-start,1),flush=True)
                files.append(path)
    if a.recovery:
        report=dict(policy=contract['digest'],step=step,cases=recovered)
        for split in ('train','diagnostic'):
            values=[r['gain'] for r in recovered if r['split']==split]
            if values:
                report[split]=dict(count=len(values),mean_gain=float(np.mean(values)),wins=sum(x>.5 for x in values),
                                   losses=sum(x<-.5 for x in values))
                print(split,report[split])
        a.recovery.write_text(json.dumps(report,indent=2))
    else:
        summarize(folder,files)


if __name__=='__main__':
    from scripts.evaluate_fold_response import paused
    with paused():
        main()
