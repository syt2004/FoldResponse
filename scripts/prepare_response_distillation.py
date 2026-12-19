"""Bind verified six-command training prefixes to their source simulation and policy."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_fold_response import OUT,ROOT,read,save,paused,checkpoint_digest
from fold_env.response_selection import Outcome,H
from fold_env.material_response import slices


def prepare(data,source,lr,weight,interval,review):
    run=OUT/'frozen'/source
    contract=read(data/'contract.json')
    origin=read(run/'origin.json')
    assert contract['digest']==origin['sha256']==checkpoint_digest(run/'latest.pt')
    assert contract['world']==checkpoint_digest(OUT/'world/world.pt')
    base=read(OUT/'policy/run.json')['config']
    index=read(ROOT/base['cache']/'index.json')
    assert contract['dataset']==index['identity']
    train={e['name']:e for e in index['episodes'] if e['split']=='train'}
    allowed={e['task'] for e in train.values()}-set(read(OUT/'world_branches/contract.json')['diagnostic'])
    layout=slices(index['shapes'])
    path=data/'corrections.npz'
    audits=[]
    with np.load(path,allow_pickle=False) as arr:
        assert len(arr['name'])==len(set(arr['name']))>0
        assert np.isfinite(arr['state']).all() and np.isfinite(arr['commands']).all()
        for i,name in enumerate(arr['name']):
            with np.load(data/'windows'/(name+'.npz'),allow_pickle=False) as window:
                d=json.loads(str(window['report']))
                e=train[d['episode']]
                assert d['split']==arr['split'][i]=='train' and d['task'] in allowed
                assert e['prefix_group']==arr['group'][i]==d['group'] and e['task']==arr['work'][i]==d['task']
                assert d['accepted'] and arr['verified'][i] and len(d['checks'])==3
                assert all(v['bodies']<=2 and v['pairs']<100 and v['clearance']>=0 for v in d['checks'])
                assert np.array_equal(arr['state'][i],window['state'])
                assert np.array_equal(arr['commands'][i],window['commands'])
                assert np.array_equal(window['commands'],window['candidates'][d['best_tested']])
                assert arr['length'][i]==len(window['selected_ends'])==H
                score=Outcome(window['state'],layout)
                rows=[]
                for label,k in [('original','original'),('selected','commands')]:
                    trace={key:window[label+'_'+key] for key in ('points','actions','contact','ends')}
                    assert trace['ends'][-1]==len(trace['actions'])==len(trace['contact'])
                    assert (np.diff(trace['ends'])>0).all()
                    rows.append(score.actual(trace,window[k]))
                gain=rows[1]['score']-rows[0]['score']
                assert rows[1]['valid'] and gain>.75 and np.isclose(arr['gain'][i],gain)
                audits.append(dict(window=str(name),task=d['task'],phase=d['phase'],gain=gain,
                                   before=rows[0],after=rows[1],surface_checks=d['checks']))
    record=dict(corrections_sha256=checkpoint_digest(path),step=origin['step'],windows=audits,
        scope='Same-state assisted verification with three surface samples per selected window. No full collision solve.')
    save(data/'verified.json',record)
    print('verified',len(audits),'works',len(set(x['task'] for x in audits)))
    for name in ('policy','control'):
        config=read(OUT/name/'run.json')['config']
        config.update(learning_rate=lr,validation_every=review,checkpoint_every=review,
            cuda_training_graph=True,cuda_augmentation_graph=True,
            offline_intervention='Continue from the frozen imitation endpoint with verified short recovery targets.',
            response_distillation=dict(data=str(path.relative_to(ROOT)),sha256=record['corrections_sha256'],
                train_works=sorted(allowed),interval=interval,batch_size=32,weight=weight))
        save(ROOT/'configs'/('fold_response_'+name+'_distill_v1.json'),config)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=OUT/'selected')
    parser.add_argument('--source',default='step2')
    parser.add_argument('--lr',type=float,default=.00004)
    parser.add_argument('--weight',type=float,default=.04)
    parser.add_argument('--interval',type=int,default=4)
    parser.add_argument('--review',type=int,default=1000)
    args=parser.parse_args()
    with paused():
        prepare(args.folder.resolve(),args.source,args.lr,args.weight,args.interval,args.review)
