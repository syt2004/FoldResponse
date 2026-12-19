"""Re-use probe corrections only if ranked highly without fitting to that work."""
from pathlib import Path
import json,sys,os
import numpy as np
import statistics
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.refine_response import summarize
from scripts.evaluate_fold_response import OUT,read,save,checkpoint_digest
from fold_env.material_response import slices
from fold_env.response_selection import Outcome
from fold_env.response_calibration import fit,features,calibrated_scores
from fold_env.response_scene import CACHE


def main():
    src=OUT/'probe'
    new=OUT/'corrected'
    result=OUT/'combined'
    (result/'windows').mkdir(parents=True,exist_ok=True)
    layout=slices(read(CACHE/'index.json')['shapes'])
    calibration=read(OUT/'calibrator.json')
    locked=read(new/'contract.json')
    assert locked['scorer']==checkpoint_digest(OUT/'calibrator.json')
    assert locked['digest']==read(src/'contract.json')['digest']==calibration['source']
    examples=[]
    for name in calibration['windows']:
        with np.load(src/'windows'/(name+'.npz')) as a:
            d=json.loads(str(a['report']))
            assert d['split']=='train'
            geom=Outcome(a['state'],layout)
            x=features(geom,a['candidates'],np.asarray(d['predicted']))
            y=[d['measured'][str(i)]['score']-d['original']['score'] for i in [6,7,8]]
            examples.append((d['task'],x[[6,7,8]],np.clip(y,-5,5)))
    rows=[]
    files=[]
    for folder in [src,new]:
        for path in sorted((folder/'windows').glob('*.npz')):
            if '.tmp.' in path.name:
                continue
            with np.load(path) as data:
                row=json.loads(str(data['report']))
                if row['split']!='train' or not row['accepted']:
                    continue
                choice=row['best_tested']
                if folder==src:
                    others=[item for item in examples if item[0]!=row['task']]
                    ranking=fit(others)
                    assert row['task'] not in ranking['works']
                    geom=Outcome(data['state'],layout)
                    scores=calibrated_scores(geom,data['candidates'],np.asarray(row['predicted']),ranking)
                else:
                    scores=np.asarray(row['predicted'])
                order=(np.argsort(-scores[1:])[:2]+1).tolist()
                ratio=row['measured'][str(choice)]['ticks']/row['original']['ticks']
                keep=bool(choice in order and ratio<=1.35)
                rows.append(dict(window=path.stem,origin=folder.name,top2=order,chosen=choice,
                           gain=row['gain'],duration_ratio=ratio,keep=keep))
                if keep:
                    dest=result/'windows'/path.name
                    if not dest.exists():
                        os.link(path,dest)
                    assert os.path.samefile(dest,path)
                    files.append(dest)
    assert files and len(files)==len(set(files))
    save(result/'contract.json',dict(locked,ops=[1,3],source='Cross-fitted second operation and fresh fourth operation'))
    save(result/'inclusion.json',rows)
    summarize(result,files,verbose=False)
    # The two source runs have different candidate budgets and scoring heads.
    # Do not summarize their original, pre-calibration ranking as the final selector.
    included=[r for r in rows if r['keep']]
    counts=read(result/'summary.json')['train']
    save(result/'summary.json',dict(windows=len(included),works=counts['works'],
         median_duration_ratio=statistics.median(r['duration_ratio'] for r in included),
         mean_selected_gain=statistics.mean(r['gain'] for r in included),
         first_ranked_selected=sum(r['top2'][0]==r['chosen'] for r in included),
         scope='Verified training prefixes only. Independent diagnostic ranking is in corrected/ranking.json.'))
    print(json.dumps(read(result/'summary.json')))


if __name__=='__main__':
    main()
