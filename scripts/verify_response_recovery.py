"""Replay the fixed, measured corrective micro-rollouts for frozen policies."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_fold_response import paused,OUT,read,save,checkpoint_digest
from scripts.response_branches import operation_sources,execute,DIAGNOSTIC
from scripts.audit_response_policy import load
from fold_env.material_response import slices
from fold_env.response_scene import CACHE,REFERENCE
from fold_env.response_selection import Outcome,propose


def summarize(records,names):
    result={}
    for split in ['train','diagnostic']:
        subset=[r for r in records if r['split']==split]
        if not subset:
            continue
        result[split]={}
        for name in names:
            gain=np.array([r[name]['score']-r['original']['score'] for r in subset])
            result[split][name]=dict(count=len(subset),gain=float(gain.mean()),
                median_gain=float(np.median(gain)),wins=int((gain>.25).sum()),losses=int((gain<-.25).sum()),
                before_progress_mm=float(np.mean([r['original']['progress_mm'] for r in subset])),
                after_progress_mm=float(np.mean([r[name]['progress_mm'] for r in subset])),
                before_ticks=sum(r['original']['ticks'] for r in subset),
                after_ticks=sum(r[name]['ticks'] for r in subset),
                before_grips=sum(r['original']['grip'] for r in subset),
                after_grips=sum(r[name]['grip'] for r in subset))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--names',nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.2)
    models={}
    hashes={}
    for name in args.names:
        path=OUT/'frozen'/name/'latest.pt'
        model,stats,_=load(path,'cuda')
        model.frozen_samplers={}
        hashes[name]=checkpoint_digest(path)
        models[name]=model,stats
    index=read(CACHE/'index.json')
    layout=slices(index['shapes'])
    episodes={e['name']:e for e in index['episodes'] if e['split']=='train'}
    sources={}
    for folder in ['corrected','combined']:
        for path in (OUT/folder/'windows').glob('*.npz'):
            with np.load(path) as data:
                r=json.loads(str(data['report']))
                if (r['split']=='train')!=(folder=='combined'):
                    continue
                assert (r['task'] in DIAGNOSTIC)==(r['split']=='diagnostic')
                sources.setdefault((r['episode'],r['operation']),{})[r['phase']]=path
    result=dict(policies=hashes,records=[])
    if args.output.exists():
        result=read(args.output)
        assert result['policies']==hashes
    seen={r['name'] for r in result['records']}
    cfg=read(REFERENCE)
    for (episode,op),lookup in sources.items():
        lookup={k:v for k,v in lookup.items() if v.stem not in seen}
        if not lookup:
            continue
        for _,stream in operation_sources(episodes[episode],[op],cfg,mid=True):
            for scene,_,metadata in stream:
                phase=metadata['phase']
                if phase not in lookup:
                    continue
                path=lookup.pop(phase)
                with np.load(path) as data:
                    r=json.loads(str(data['report']))
                    start=scene.fork()
                    for q in data['warm']:
                        start.advance(q)
                    state=start.state()
                    np.testing.assert_allclose(state,data['state'],atol=1e-6,rtol=1e-6)
                    out=Outcome(state,layout)
                    row=dict(name=path.stem,work=r['task'],split=r['split'],original=r['original'])
                    for name,(policy,stats) in models.items():
                        cmd=propose(policy,stats,state,r['seed']+1,n=1)[0]
                        row[name]=out.actual(execute(start,cmd),cmd)
                    result['records'].append(row)
                    result['summary']=summarize(result['records'],args.names)
                    save(args.output,result)
                    print(row['name'],[round(row[k]['score']-row['original']['score'],3)
                                       for k in args.names],flush=True)
                if not lookup:
                    break
        if lookup:
            raise ValueError('Failed to reproduce a recorded decision boundary')
    print(result['summary'])


if __name__=='__main__':
    with paused():
        main()
