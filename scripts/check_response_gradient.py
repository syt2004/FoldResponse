"""Isolate the material loss gradient on the train split, independent of the policy loss."""
from pathlib import Path
import sys, json, argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from fold_env.response_data import load_branches
from fold_env.material_response import MaterialEncoder,triplets,metric_loss,response_distance,slices
from scripts.train_response_world import batch,OUTPUT


def main():
    p=argparse.ArgumentParser()
    p.add_argument('policy',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    tr,_,_,sh=load_branches(OUTPUT/'world_branches')
    data=batch(tr,sh,'cpu')
    model=MaterialEncoder(sh)
    source=torch.load(args.policy,map_location='cpu',weights_only=False)
    model.load_state_dict({k[len('material_encoder.'):]:v for k,v in source['model'].items()
                           if k.startswith('material_encoder.')})
    d,ok=response_distance(data['state'],data['flow'],data['contact'],slices(sh))
    works=sorted(set(r['meta']['task'] for r in tr))
    w=torch.tensor([works.index(r['meta']['task']) for r in tr])
    result=dict(step=source['step'])
    for kind in ['extreme','near_pose']:
        pose=data['state'][:,-1,slices(sh)['control_targets']] if kind=='near_pose' else None
        pairs=triplets(d,ok,w,pose)
        assert (w[pairs[:,0]]!=w[pairs[:,2]]).all() and (w[pairs[:,0]]!=w[pairs[:,1]]).all()
        z=model(data['state'])
        loss,gap=metric_loss(z,pairs)
        grads=torch.autograd.grad(loss,tuple(model.parameters()))
        with torch.no_grad():
            norm=float(torch.sqrt(sum(x.square().sum() for x in grads)))
            result[kind]=dict(pairs=len(pairs),loss=float(loss),mean_margin=float(gap),
                unweighted_grad_norm=norm,
                weighted_grad_norm=norm*source['config']['material_response']['metric_weight'])
    print(result)
    args.output.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
