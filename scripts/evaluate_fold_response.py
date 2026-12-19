"""Build and run paired, frozen, fresh-start assisted evaluations."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fold_env.training_phase import checkpoint_digest,RunActivityLock,require_latest_checkpoint

OUT=ROOT/'outputs/fold_response_v1'
BASE=ROOT/'outputs/training/shared_diffusion_wrist_anchor_v1/frozen_inference_222594'
UNSEEN=ROOT/'outputs/evaluation/unseen_checkpoint_comparison_20261212'
RUNTIME=UNSEEN/'frozen_four_holdouts_runtime.json'


def read(p):
    return json.loads(p.read_text())


def save(p,record):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)


def prepare():
    history=read(BASE/'final_verified23_manifest_20261210.json')
    cfg=read(RUNTIME)
    ref=read(Path(history['runtime']))
    assert all(cfg.get(k)==v for k,v in ref.items() if k not in ['final_test_works','development_works'])
    assert not cfg['final_test_works'] and set(cfg['development_works'])=={'heart','cup','rocket','penguin'}
    seeds={r['work']:read(Path(r['run'])/'report.json')['seed'] for r in history['works']}
    assert len(seeds)==23 and set(seeds).isdisjoint(cfg['development_works'])
    rng=random.Random(20261215)
    fixed=['yacht','bird','tulip','sloth']
    random_five=rng.sample(sorted(set(seeds)-set(fixed)),5)
    for r in read(UNSEEN/'plan.json')['cases']:
        w,version=r['id'].rsplit('_',1)
        if version=='222594':
            seeds[w]=int(r['command'][r['command'].index('--seed')+1])
    assert len(seeds)==27
    cases=[]
    for work,seed in seeds.items():
        for condition in ('nominal','perturbed'):
            cases.append(dict(work=work,condition=condition,seed=seed if condition=='nominal' else rng.randrange(2**30),
                cohort='unseen' if work in cfg['development_works'] else 'regression' if work in fixed else
                       'random' if work in random_five else 'other_train'))
    weak=dict(cfg)
    weak.pop('terminal_fold_feedback')
    path=OUT/'weak_runtime.json'
    save(path,weak)
    plan=dict(runtime=str(RUNTIME),runtime_sha256=checkpoint_digest(RUNTIME),weak_sha256=checkpoint_digest(path),
        old=history['policy'],old_sha256=history['policy_sha256'],wall_seconds=1800,
        max_steps=250000,max_operation_steps=24000,random_five=random_five,cases=cases)
    target=OUT/'protocol.json'
    if target.exists() and read(target)!=plan:
        raise ValueError('Paired case list changed')
    save(target,plan)
    print('Fixed',fixed,'random',random_five,'unseen',cfg['development_works'])


@contextlib.contextmanager
def paused():
    with contextlib.ExitStack() as stack:
        for run in ['policy','plain','control','control_distill','zero_prefix','policy_long']:
            if (OUT/run).is_dir():
                stack.enter_context(RunActivityLock(OUT/run))
        yield


def freeze(run,name):
    path=OUT/'frozen'/name
    path.mkdir(exist_ok=True,parents=True)
    source=OUT/run/'latest.pt'
    if run=='old':
        source=Path(read(OUT/'protocol.json')['old'])
        assert checkpoint_digest(source)==read(OUT/'protocol.json')['old_sha256']
        step=222594
    else:
        current=read(OUT/run/'status.json')
        if current.get('status')=='training' or current!=read(OUT/run/'training_exit.json'):
            raise ValueError('Wait for training exit')
        step=current['step']
        require_latest_checkpoint(OUT/run,source)
    target=path/'latest.pt'
    if not target.exists():
        os.link(source,target)
    digest=require_latest_checkpoint(path,source)
    record=dict(checkpoint=str(target),sha256=digest,step=step,run=run)
    save(path/'origin.json',record)
    print(record)


def launch(args):
    plan=read(OUT/'protocol.json')
    directory=OUT/'frozen'/args.name
    model=read(directory/'origin.json')
    checkpoint=directory/'latest.pt'
    assert require_latest_checkpoint(directory,checkpoint)==model['sha256']
    config=OUT/'weak_runtime.json' if args.mode=='weak' else RUNTIME
    assert checkpoint_digest(config)==plan['weak_sha256' if args.mode=='weak' else 'runtime_sha256']
    by_case={(x['work'],x['condition']):x for x in plan['cases']}
    for work in args.works:
        case=by_case[(work,args.condition)]
        folder=OUT/'evaluation'/args.name/args.mode/(work+'_'+args.condition)
        folder.mkdir(exist_ok=True,parents=True)
        out=folder/'rollout'
        command=['bash','scripts/run_uipc_direct_python.sh','scripts/rollout_shared_diffusion.py',
            '--config',str(config),'--policy',str(checkpoint),'--work',work,'--condition',args.condition,
            '--seed',str(case['seed']),'--output',str(out),'--max-operation-steps',str(plan['max_operation_steps']),
            '--max-steps',str(plan['max_steps']),'--wall-seconds',str(plan['wall_seconds']),'--trace-actor-plans']
        if args.mode in ('hold_current','hold_after_capture'):
            command.extend(['--diagnostic-policy-ablation',args.mode,'--diagnostic-steps','5000'])
        if work=='yacht' and args.condition=='nominal':
            y=read(BASE/'final_common_batch01.json')['cases'][0]['command']
            command+=y[y.index('--regression-case'):]
        spec=dict(case=case,model=model,command=command,mode=args.mode,fast_ddim=True)
        existing=read(folder/'spec.json') if (folder/'spec.json').exists() else None
        bounded=bool(existing.get('geometry_bounds')) if existing else (OUT/'bounds_parity.json').is_file()
        if bounded:
            spec['geometry_bounds']=True
        if existing and spec!=existing:
            raise ValueError('Existing result uses a different contract')
        save(folder/'spec.json',spec)
        if not out.exists():
            t=time.monotonic()
            with (folder/'execution.log').open('w') as log:
                ret=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,FOLD_FAST_DDIM='1',FOLD_COMPACT_TICKS='1',
                             FOLD_GEOMETRY_BOUNDS='1' if bounded else '0'))
            save(folder/'exit.json',dict(returncode=ret.returncode,seconds=time.monotonic()-t))
        if not (out/'report.json').exists():
            raise RuntimeError(f'Missing report. See {folder}/execution.log')
        report=read(out/'report.json')
        assert report['policy_sha256']==model['sha256']
        complete=bool(report['completed'] and not report['failure'] and not report.get('diagnostic'))
        row=dict(**case,step=model['step'],complete=complete,failure=report['failure'],
            operations=len(report['operation_reports']),ticks=report['steps'],wall_seconds=report['wall_seconds'])
        save(folder/'result.json',row)
        print(row,flush=True)
        if args.render and complete and not (out/'replay.mp4').exists():
            with (folder/'render.log').open('w') as log:
                subprocess.run(['python3','scripts/render_policy_artifacts.py',str(out),'--fps','5'],
                    cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--freeze',choices=['old','policy','control','plain','control_distill','zero_prefix','policy_long'])
    parser.add_argument('--name')
    parser.add_argument('--works',nargs='+')
    parser.add_argument('--condition',choices=['nominal','perturbed'],default='nominal')
    parser.add_argument('--mode',choices=['standard','weak','hold_current','hold_after_capture'],default='standard')
    parser.add_argument('--render',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        prepare()
    else:
        if not args.name or not (args.works or args.freeze):
            parser.error('Choose model name and frozen checkpoint or works')
        with paused():
            if args.freeze:
                freeze(args.freeze,args.name)
            if args.works:
                launch(args)
