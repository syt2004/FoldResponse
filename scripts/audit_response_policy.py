"""Same observed states and diffusion noise in all interventions. No simulation."""
import sys,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from fold_env.diffusion_data import ChunkData
from fold_env.offline_training_review import action_errors,hand_transition_counts,summarize_transition_counts
from fold_env.shared_diffusion import SharedDiffusion


def load(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    c=ck['config']
    assert c['action_representation']=='absolute'
    model=SharedDiffusion(c,ck['shapes']).to(device).eval()
    model.load_state_dict(ck['ema'],strict=True)
    model.set_observation_statistics(ck['stats'])
    stats={k:torch.as_tensor(v,device=device) for k,v in ck['stats'].items()}
    return model,stats,ck['step']


@torch.no_grad()
def test(model,stats,data,split,batches,device,seed):
    rng=np.random.default_rng(seed)
    modes=['on','off','shuffle'] if model.config.get('material_response') else ['base']
    errors={k:[] for k in modes}
    event={k:[] for k in modes}
    works=[]
    for i in range(batches):
        raw,label,_,w=data.sample(rng,64,split)
        works.extend(w)
        x=((torch.tensor(raw,device=device)-stats['obs_mean'])/stats['obs_std']).clamp(-10,10)
        y=(torch.tensor(label,device=device)-stats['action_mean'])/stats['action_scale']
        first=None
        for mode in modes:
            model.material_ablation=mode
            gen=torch.Generator(device=device).manual_seed(seed+i+400)
            pred,_=model.predict(x,gen,action_active=stats['action_active'])
            if first is None:
                first=pred
            e=action_errors(pred,y,stats,model.config['execute_steps'])
            change=action_errors(pred,first,stats,model.config['execute_steps'])
            e.update({k+'_change':v for k,v in change.items()})
            errors[mode].append(e)
            event[mode].append(hand_transition_counts(pred,y,stats))
    model.material_ablation=None
    out={}
    for mode in modes:
        err={k:np.concatenate([a[k] for a in errors[mode]]) for k in errors[mode][0]}
        out[mode]={k:float(v.mean()) for k,v in err.items()}
        out[mode]['events']=summarize_transition_counts(event[mode],works)['overall']
        out[mode]['windows']=len(works)
        out[mode]['works']=sorted(set(works))
        out[mode]['by_work_mm']={w:float(10*err['executed_wrist_position_cm'][np.array(works)==w].mean())
                                 for w in sorted(set(works))}
        print(split,mode,'wrist mm, joint deg, wrist delta mm',
              round(10*out[mode]['executed_wrist_position_cm'],3),round(out[mode]['executed_joint_mae_degrees'],3),
              round(10*out[mode]['executed_wrist_position_cm_change'],3),flush=True)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('policies',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--batches',type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(.14)
    results=[]
    for path in a.policies:
        model,s,step=load(path,a.device)
        print(path,step)
        c=model.config
        data=ChunkData(c['cache'],c['observation_steps'],c['prediction_steps'],c['action_representation'],
            .05,.25,.15,c['observation_offsets'])
        row=dict(path=str(path),step=step,seed=58171)
        for j,split in enumerate(('valid','train')):
            row[split]=test(model,s,data,split,a.batches,a.device,58171+j)
        results.append(row)
        a.out.write_text(json.dumps(results,indent=2,allow_nan=False))
        del model


if __name__=='__main__':
    main()
