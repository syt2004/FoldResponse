"""Training-only branch contract, audit and geometry-based held-out filtering."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import numpy as np
from fold_env.response_scene import CACHE, REFERENCE


def fields(shapes):
    output, start = {},0
    for name,n in sorted(shapes.items()):
        output[name] = slice(start,start+n)
        start += n
    return output


def load_branches(folder):
    folder = Path(folder)
    index=json.loads((CACHE/'index.json').read_text())
    contract=json.loads((folder/'contract.json').read_text())
    if contract['source']!=index['identity'] or contract['runtime']!=hashlib.sha256(REFERENCE.read_bytes()).hexdigest():
        raise ValueError('Dataset or executor changed')
    train={e['name']:e for e in index['episodes'] if e['split']=='train'}
    slices=fields(index['shapes'])
    records=[]
    for file in sorted(folder.glob('*.npz')):
        if file.name.endswith('.tmp.npz'):
            continue
        with np.load(file,allow_pickle=False) as f:
            meta=json.loads(str(f['details']))
            source=train[meta['episode']]
            expected='diagnostic' if source['task'] in contract['diagnostic'] else 'train'
            if (meta['task']!=source['task'] or meta['group']!=source['prefix_group'] or
                    meta['split']!=expected or meta['probes']!=contract['probes'] or
                    meta['engine']!='kinematic_assisted_demo_v1' or meta['dt']!=.02):
                raise ValueError(f'Unexpected branch provenance {file}')
            state,cmd,grip,paper=f['state'],f['commands'],f['grasp'],f['points']
            initial=f['paper0']
            ends,starts=f['ends'],f['starts']
            actions,ts=f['actions'],f['timestamps']
            count,h=cmd.shape[:2]
            if not (state.shape==(5,sum(index['shapes'].values())) and cmd.shape==(len(contract['probes']),contract['horizon'],76)
                    and actions.shape==(ends[:,-1].sum(),56) and paper.shape==(count,h,477,3)
                    and np.array_equal(np.diff(np.r_[starts,len(actions)]),ends[:,-1])
                    and (np.diff(ends,axis=1)>0).all() and (ends>0).all()
                    and np.allclose(ts[starts[:,None]+ends-1],ends*meta['dt'])
                    and np.array_equal(f['contact'][starts[:,None]+ends-1],grip)
                    and np.allclose(initial,state[-1,slices['paper']].reshape(-1,8)[:,:3],atol=2e-6)
                    and np.allclose(cmd[0],state[-1,slices['control_targets']],atol=2e-6)
                    and all(np.isfinite(a).all() for a in (actions,cmd,state,paper,f['targets']))):
                raise ValueError(f'Broken transition/window {file}')
            g=state[-1,slices['goal']]
            moving=g[8:485].astype(bool)
            # Approximate duplicate check across different task names, in the shared local frame.
            descriptor = np.r_[g[:4],g[8:962],g[-1431:],initial.ravel(),state[-1,slices['control_targets']]]
            records.append(dict(name=file.stem,meta=meta,state=state,commands=cmd,contact=grip,
                flow=paper-initial,descriptor=descriptor,steps=len(actions),moving=moving,
                initial_contact=state[-1,slices['grasp_assist']][::2]))
    if not records:
        raise ValueError('No branch records')
    training=[r for r in records if r['meta']['split']=='train']
    val=[r for r in records if r['meta']['split']=='diagnostic']
    if not training or not val:
        raise ValueError('Missing held-out or training branches')
    if {r['meta']['group'] for r in training} & {r['meta']['group'] for r in val}:
        raise ValueError('Shared-prefix leakage')
    refs=np.stack([r['descriptor'] for r in training])
    duplicates=[r['name'] for r in val if np.min(np.abs(refs-r['descriptor']).max(1))<.001]
    val=[r for r in val if r['name'] not in duplicates]
    return training,val,duplicates,index['shapes']


def summary(records):
    grasp=release=action=0
    for r in records:
        last=r['contact'][:,-1].max(1)
        if last.min()!=last.max():
            if r['initial_contact'].any():
                release+=1
            else:
                grasp+=1
        response=np.linalg.norm(r['flow'][:,-1][:,r['moving']],axis=2).mean(1)
        action+=int(np.ptp(response)>.002)
    return dict(anchors=len(records),branches=sum(len(r['commands']) for r in records),
        simulated_steps=sum(r['steps'] for r in records),repeated_exact=sum(r['meta']['verified'] for r in records),
        phases=dict(Counter(r['meta']['phase'] for r in records)),
        works=sorted({r['meta']['task'] for r in records}),capture_contrasts=grasp,
        release_contrasts=release,motion_contrasts_over_2mm=action)


def audit(folder):
    tr,va,duplicates,_=load_branches(folder)
    report=dict(train=summary(tr),diagnostic=summary(va),excluded_overlaps=duplicates,
                scope='Assisted kinematic branches only. No training on diagnostic prefixes.')
    report['ready']=all(x['capture_contrasts']>0 and x['motion_contrasts_over_2mm']>0 and
                        x['release_contrasts']>0 and x['repeated_exact']>0 for x in (report['train'],report['diagnostic']))
    return report


if __name__=='__main__':
    from fold_env.response_scene import OUTPUT
    report=audit(OUTPUT/'branches')
    print(json.dumps(report,indent=2))
    (OUTPUT/'branch_audit.json').write_text(json.dumps(report,indent=2)+'\n')
