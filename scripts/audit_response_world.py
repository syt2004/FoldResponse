"""Evaluate untouched later-fold probes after fitting, without selecting on them."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.train_response_world import batch,gallery,evaluate,ResponseWorld,slices,OUTPUT
from fold_env.response_data import audit,load_branches,summary


def main():
    torch.set_num_threads(1)
    folder=OUTPUT/'world_branches'
    report=audit(folder)
    (OUTPUT/'branch_audit.json').write_text(json.dumps(report,indent=2))
    train,val,_,shapes=load_branches(folder)
    extra,diag,_,_=load_branches(OUTPUT/'branches')
    locked={x.stem for x in folder.glob('*.npz')}
    subset=[x for x in diag if x['name'] not in locked]
    tr=batch(train,shapes,'cpu')
    report=dict(locked_input=report,additional_diagnostic=summary(subset),variants={},
        additional_training_sources_not_fitted=sum(x['name'] not in locked for x in extra))
    for variant in ['world','world_plain','world_no_metric','world_state']:
        path=OUTPUT/variant
        obj=torch.load(path/'world.pt',map_location='cpu',weights_only=False)
        assert obj['split']['train']==[x['name'] for x in train]
        assert obj['split']['diagnostic']==[x['name'] for x in val]
        wm=ResponseWorld(shapes)
        wm.load_state_dict(obj['model'])
        d=batch(subset,shapes,'cpu')
        gallery(tr,d,shapes)
        if obj['metrics']['state_only']:
            d['commands']=d['state'][:,-1,None,None,slices(shapes)['control_targets']].expand_as(d['commands'])
        metrics=evaluate(wm,d)
        report['variants'][variant]=dict(selected=obj['metrics'],same_steps=json.loads(
            (path/'metrics.jsonl').read_text().splitlines()[-1]),later_folds=metrics)
        print(variant,{k:round(metrics[k],4) for k in ('moving_mm','shuffled_mm','rank','contact_balanced','retrieval_error')})
    (OUTPUT/'module_evidence.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
