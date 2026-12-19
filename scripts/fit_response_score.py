"""Calibrate the held-turn response readout on training-only directional probes."""
from pathlib import Path
import sys,json,itertools,argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fold_env.response_calibration import features,fit,calibrated_scores
from fold_env.response_selection import Outcome
from fold_env.material_response import slices
from fold_env.response_scene import OUTPUT,CACHE
from scripts.response_branches import DIAGNOSTIC
from scripts.evaluate_fold_response import read,save,checkpoint_digest


def report(path,layout,calibration):
    metrics=[]
    for p in sorted((path/'windows').glob('*.npz')):
        if '.tmp.' in p.name:
            continue
        with np.load(p) as data:
            r=json.loads(str(data['report']))
            if r['split']!='diagnostic':
                continue
            assert r['task'] in DIAGNOSTIC
            outcome=Outcome(data['state'],layout)
            raw=np.array(r.get('uncalibrated',r['predicted']))
            q=data['candidates']
            fitted=calibrated_scores(outcome,q,raw,calibration)
            without=calibrated_scores(outcome,q,np.zeros_like(raw),calibration)
            def gain(ids):
                return max([0.]+[r['measured'][str(i)]['score']-r['original']['score'] for i in ids
                                     if r['measured'][str(i)]['valid']])
            def top2(scores):
                return gain((1+np.argsort(-scores[1:]))[:2])
            ids=range(1,len(q))
            random=float(np.mean([gain(pair) for pair in itertools.combinations(ids,2)]))
            metrics.append(dict(name=p.stem,task=r['task'],raw=top2(raw),calibrated=top2(fitted),
                 no_world_score=top2(without),random=random,best=gain(ids)))
    if not metrics:
        return None
    return dict(count=len(metrics),details=metrics,
        **{k:float(np.mean([r[k] for r in metrics])) for k in ('raw','calibrated','no_world_score','random','best')})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=OUTPUT/'probe')
    parser.add_argument('--output',type=Path,default=OUTPUT/'calibrator.json')
    parser.add_argument('--audit',type=Path,help='Evaluate an already frozen readout on a separate diagnostic cohort')
    args=parser.parse_args()
    layout=slices(read(CACHE/'index.json')['shapes'])
    if args.audit:
        scorer=read(args.output)
        evidence=report(args.audit,layout,scorer)
        print({k:v for k,v in evidence.items() if k!='details'})
        save(args.audit/'ranking.json',evidence)
        return
    contract=read(args.input/'contract.json')
    assert contract['probe'] and contract['world']==checkpoint_digest(OUTPUT/'world/world.pt')
    assert contract['digest']==checkpoint_digest(OUTPUT/'frozen/step2/latest.pt')
    rows=[]
    names=[]
    for p in sorted((args.input/'windows').glob('*.npz')):
        if '.tmp.' in p.name:
            continue
        with np.load(p,allow_pickle=False) as data:
            r=json.loads(str(data['report']))
            assert r['split']=='train' and r['task'] not in DIAGNOSTIC
            outcome=Outcome(data['state'],layout)
            if not outcome.held or outcome.release:
                continue
            ids=data['tested']
            x=features(outcome,data['candidates'],np.asarray(r['predicted']))
            # Recompute the observed response from saved paper and grip traces.
            measured=outcome.score(data['probe_points'],data['probe_contact'],data['candidates'][ids])
            assert ids[0]==0 and set((6,7,8))<=set(ids.tolist())
            eligible=np.isin(ids,[6,7,8])
            assert all(np.isclose(r['measured'][str(j)]['score'],m,atol=1e-4) for j,m in zip(ids,measured))
            rows.append((r['task'],x[ids[eligible]],(measured[eligible]-measured[0]).clip(-5,5)))
            names.append(p.stem)
    result=fit(rows)
    result.update(world=contract['world'],source=contract['digest'],windows=names,
        scope='Held-fold short response ridge readout. Only training works enter fit and penalty selection.')
    print('local calibration',len(names),result['works'],result['grouped_mae'])
    save(args.output,result)
    evidence=report(OUTPUT/'mid',layout,result)
    print({k:v for k,v in evidence.items() if k!='details'})
    save(args.output.with_suffix('.development.json'),evidence)


if __name__=='__main__':
    main()
