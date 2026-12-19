"""Confirm DDIM replay and candidate scoring without stepping any simulator."""
from pathlib import Path
import sys,json,argparse,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from scripts.audit_response_policy import load
from fold_env.response_scene import OUTPUT,REFERENCE
from fold_env.response_selection import Outcome,options,propose
from fold_env.material_response import ResponseWorld,slices


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('policy',type=Path)
    a=parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    model,stats,step=load(a.policy,'cuda')
    ck=torch.load(OUTPUT/'world/world.pt',map_location='cpu',weights_only=False)
    wm=ResponseWorld(ck['shapes']).to('cuda').eval()
    wm.load_state_dict(ck['model'])
    cfg=json.loads(REFERENCE.read_text())
    cal=json.load(open(cfg['contact_correction']['calibration']))
    states=[np.load(p)['state'] for p in sorted((OUTPUT/'world_branches').glob('*.npz'))[::9]]
    result={'step':step}
    for batch in [1,3]:
        rows=[]
        for fast in [False,True]:
            model.frozen_samplers={} if fast else None
            propose(model,stats,states[0],23,batch)
            before=time.monotonic()
            rows.append(np.stack([propose(model,stats,s,i,batch) for i,s in enumerate(states)]))
            elapsed=(time.monotonic()-before)/len(states)
            print('batch',batch,'graph',fast,'latency',elapsed)
            result[str((batch,fast))]=elapsed
        delta=float(np.max(np.abs(rows[0]-rows[1])))
        print('max command diff',delta)
        result['max_error_'+str(batch)]=delta
        assert delta<=1e-6
        for state,sample in zip(states,rows[0]):
            o=Outcome(state,slices(ck['shapes']))
            names,c=options(sample,o.current,cal,o.release)
            scores=o.rank(wm,state,c)
            assert scores.shape==(len(names),) and np.isfinite(scores).all()
    (OUTPUT/'inference_parity.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
