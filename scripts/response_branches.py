"""Collect paired short actions in the assisted kinematic environment."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import sys
import h5py
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fold_env.response_scene import (ResponseScene,CACHE,OUTPUT,REFERENCE,ROOT,OrigamiTask,transform_commands)

H = 6
PROBES = ('hold','reference','early_close','open','offset','lift','delay')
DIAGNOSTIC = {'sloth','cat_face','paper_bird','shield'}
FINGERS = np.r_[16:38,54:76]


def candidates(current, chunk):
    c = np.repeat(chunk[None],len(PROBES),axis=0)
    c[0] = current
    c[2][:,FINGERS] = chunk[np.minimum(np.arange(H)+3,H-1)][:,FINGERS]
    c[3][:,FINGERS] = 0
    c[4,:,41] += np.linspace(.006,.03,H)
    c[5,:,45] += np.linspace(.005,.035,H)
    c[6][:,FINGERS] = np.concatenate([np.tile(current[FINGERS],(3,1)),chunk[:3,FINGERS]])
    return c


def execute(start, commands):
    scene = start.fork()
    actions,contacts,ends,points,targets = [],[],[],[],[]
    for cmd in commands:
        a,c = scene.advance(cmd)
        actions.extend(a)
        contacts.extend(c)
        ends.append(len(actions))
        points.append(scene.local_paper())
        targets.append(scene.env.last_obs['targets'])
    return dict(actions=np.asarray(actions,np.float32),contact=np.asarray(contacts,np.uint8),
                ends=np.asarray(ends,np.int32),points=np.asarray(points,np.float32),
                targets=np.asarray(targets,np.float32))


def record(start, options, out, details, verify):
    before=start.state()
    # Some finger shifts are identical in the middle of a hold.
    unique={}
    for c in options:
        if c.tobytes() not in unique:
            unique[c.tobytes()]=execute(start,c)
    results=[unique[c.tobytes()] for c in options]
    if verify:
        repeat=execute(start,options[1])
        if not all(np.array_equal(v,repeat[k]) for k,v in results[1].items()):
            raise RuntimeError('Fork is not deterministic')
    if not np.array_equal(before,start.state()):
        raise RuntimeError('Child modified parent state')
    data={k:np.stack([r[k] for r in results]) for k in ('points','ends','targets')}
    total=np.array([len(r['actions']) for r in results])
    for key in ('actions','contact'):
        data[key]=np.concatenate([r[key] for r in results])
    data['starts']=np.cumsum(np.r_[0,total[:-1]])
    data['timestamps']=np.concatenate([np.arange(1,n+1)*start.dt for n in total])
    data['grasp']=data['contact'][data['starts'][:,None]+data['ends']-1]
    data.update(state=before,paper0=start.local_paper().astype('f'),frame=start.frame,
                commands=options.astype('f'),details=json.dumps(dict(details,verified=verify,
                engine=start.cfg['simulation_mode'],dt=start.dt,start_step=start.env.steps)))
    if not np.isfinite(data['points']).all() or not np.isfinite(data['actions']).all():
        raise ValueError('Nonfinite branch')
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(out)
    return {'grasp':data['grasp'][:,-1].max(1).tolist(),
            'max_mm':round(1000*float(np.linalg.norm(data['points']-data['points'][0],axis=-1).max()),2)}


def starts(e, op, g, cfg, mesh, timestamps, positions, meta, task,mid=False):
    d=CACHE/e['name']
    lo,hi=e['boundaries'][op]
    rows=np.load(d/'native_rows.npy')[lo:hi]
    commands=np.load(d/'commands.npy')[lo:hi]
    active=np.flatnonzero(np.abs(commands[:,FINGERS]).max(1)>.12)
    if not len(active):
        return
    begin=max(0,int(active[0])-4)
    row=int(rows[begin])
    if g['obs/grasp_assist'][row,::2].any():
        return
    stamp=float(g['frames'][row,0])*meta['dt']
    pos=int(np.argmin(abs(timestamps-stamp)))
    if abs(timestamps[pos]-stamp)>.12:
        raise ValueError('Source replay clock mismatch')
    # Keep the original frame index for branch provenance.
    scene=ResponseScene(meta,task,op,mesh['positions'],mesh['triangles'],positions[pos],
                        g['obs/control_targets'][row],cfg)
    frame=g['obs/goal_world_frame'][row].reshape(4,4)
    observed=g['obs/paper'][row].reshape(-1,8)[:,:3]@frame[:3,:3].T+frame[:3,3]
    err=np.linalg.norm(scene.features.sampler.sample(positions[pos])-observed,axis=-1)
    if np.quantile(err,.95)>.004:
        raise ValueError(f'Source mesh alignment error {np.quantile(err,.95)}')
    # Preserve the recorded world-frame commands under the new local frame.
    local=transform_commands(transform_commands(commands,frame,True),scene.frame,False)
    grasp=np.flatnonzero(np.load(d/'observations.npy',mmap_mode='r')[lo:hi,
        sum(w for k,w in e['shapes'].items() if k<'grasp_assist')+2]>.5)
    if len(grasp)==0:
        return
    close=int(grasp[0])
    prompts={max(begin,close-6):'approach',max(begin,close-2):'pinch',close+3:'hold',
             close+12:'turn',close+22:'move'}
    # Only collect release examples reached by replaying this same prefix.
    if op==0:
        prompts[max(close+25,int(grasp[-1])-3)]='release'
    if mid:
        prompts={int(grasp[int((len(grasp)-1)*fraction)]):label
                 for fraction,label in [(.32,'early_fold'),(.5,'half_fold'),(.68,'press'),(.88,'finish')]}
    for i in range(begin,min(len(local)-H+1,max(prompts)+1)):
        if i in prompts:
            current=transform_commands(scene.env.last_obs['targets'],scene.frame,False)
            yield scene, candidates(current,local[i:i+H]),dict(operation=op,phase=prompts[i],
                source_row=row,mesh_frame=pos,command_index=i,mesh_p95_m=float(np.quantile(err,.95)))
        if i>=close+22 and not any(scene.env.grasp_assist.counts().values()):
            break
        if i<max(prompts):
            scene.advance(local[i])


def operation_sources(e,operations,cfg,mid=False):
    src=Path(e['source_run'])
    meta=json.loads((src/'episode/episode.json').read_text())
    assert e['split']=='train' and e['task']==meta['task']
    task=OrigamiTask(meta['origami_task'],tolerance_m=.06,support_execution=True,
        small_panel_operations=meta.get('operation_assistance',{}).get('small_panel_operations',[]))
    with np.load(meta['paper_mesh']) as f:
        mesh=dict(f)
    # Only the mesh at the first action of each operation is needed. The
    # remaining commands and observations come from the training dataset.
    with np.load(OUTPUT/'mesh_starts'/(e['name']+'.npz')) as f:
        if str(f['task']) != e['task']:
            raise ValueError('Response mesh task mismatch')
        timestamps=f['timestamps']
        positions=dict(zip(f['indices'], f['positions'], strict=True))
    with h5py.File(ROOT/cfg['dataset']/'demonstrations.hdf5','r') as f:
        g=f['data/'+e['name']]
        for op in operations:
            if op>=len(e['boundaries']):
                continue
            yield op,starts(e,op,g,cfg,mesh,timestamps,positions,meta,task,mid=mid)


def collect(e,operations,out,cfg):
    for op,stream in operation_sources(e,operations,cfg):
        prefix=f"{e['name']}_{op:02d}"
        marker=out/(prefix+'.done')
        if marker.exists():
            continue
        n=0
        for s,opts,d in stream:
            d.update(task=e['task'],episode=e['name'],group=e['prefix_group'],probes=PROBES,
                     split='diagnostic' if e['task'] in DIAGNOSTIC else 'train')
            path=out/(prefix+'_'+d['phase']+'.npz')
            if not path.exists():
                metrics=record(s,opts,path,d,verify=n==0 or d['phase']=='hold')
                print(e['task'],path.name,metrics,flush=True)
            n+=1
        marker.write_text(str(n))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--episodes',nargs='+')
    p.add_argument('--ops',type=int,nargs='+',default=[0,1])
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--output',type=Path,default=OUTPUT/'branches')
    args=p.parse_args()
    cfg=json.loads(REFERENCE.read_text())
    index=json.loads((CACHE/'index.json').read_text())
    train=[e for e in index['episodes'] if e['split']=='train']
    if args.episodes:
        train=[e for e in train if e['name'] in args.episodes]
        if set(args.episodes)!={e['name'] for e in train}:
            raise ValueError('Invalid training source')
    else:
        train=list({e['task']:e for e in reversed(train)}.values())[::-1]
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    contract=dict(source=index['identity'],runtime=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        horizon=H,diagnostic=sorted(DIAGNOSTIC),probes=list(PROBES),schema=1)
    m=out/'contract.json'
    if m.exists() and json.loads(m.read_text())!=contract:
        raise ValueError('Incompatible branch data')
    m.write_text(json.dumps(contract,indent=2))
    jobs=[(e,args.ops,out,cfg) for e in train]
    if args.workers==1:
        for job in jobs:
            collect(*job)
    else:
        from multiprocessing import get_context
        with get_context('fork').Pool(args.workers) as pool:
            pool.starmap(collect,jobs,chunksize=1)


if __name__=='__main__':
    main()
