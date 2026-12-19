"""Run the frozen nominal comparison of three archived checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import evaluate_fold_response as ev

BASE = ROOT/os.environ.get('FOLD_RUN_DIR','outputs/fold_response_100k')
OUT = BASE/'comparison'
STEPS = [14000, 25000, 90000]


def prepare(steps=STEPS, selected=None):
    end = ev.read(BASE/'policy/training_exit.json')
    assert end['step'] == 100000 and end['status'] == 'step_budget_complete'
    start = ev.read(BASE/'policy_start.json')['started']
    for filename in ('protocol.json', 'bounds_parity.json'):
        src = ev.OUT/filename
        dst = OUT/filename
        if not dst.exists():
            ev.save(dst, ev.read(src))
        assert ev.read(dst) == ev.read(src)
    for step in steps:
        src = BASE/'policy'/f'step_{step:07d}.pt'
        folder = OUT/'frozen'/str(step)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/'latest.pt'
        if not path.exists():
            os.link(src, path)
        spec = dict(checkpoint=str(path), sha256=ev.require_latest_checkpoint(folder,src),
                    step=step, run=str(src), training_seconds=round(src.stat().st_mtime-start,2))
        if (folder/'origin.json').exists():
            assert ev.read(folder/'origin.json') == spec
        ev.save(folder/'origin.json', spec)
    plan = ev.read(OUT/'protocol.json')
    works = ['yacht','heart','sunflower','cup','sloth','rocket','ladybug',
             'penguin','tulip','dog','bird','rabbit_head_v1','snake']
    assert set(works)=={c['work'] for c in plan['cases'] if c['cohort']!='other_train'}
    if selected:
        if not set(selected)<=set(works):
            raise ValueError('Expected one of '+', '.join(works))
        works=[w for w in works if w in selected]
    return [(s,w) for w in works for s in steps]


def result(step,work):
    return OUT/'evaluation'/str(step)/'standard'/(work+'_nominal')/'result.json'


def run(gpus,steps,works):
    jobs = Queue()
    cases = prepare(list(dict.fromkeys(steps)),works)
    for s,w in cases:
        if not result(s,w).is_file():
            jobs.put((s,w))
    def worker(gpu):
        while True:
            try:
                s,w = jobs.get_nowait()
            except Empty:
                return
            print('begin',gpu,s,w,flush=True)
            cmd=[sys.executable,'-u',__file__,'--case',str(s),w]
            rc=subprocess.call(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            if rc or not result(s,w).exists():
                print('execution error',s,w,rc,flush=True)
                return
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(worker,gpus))
    missing=[(s,w) for s,w in cases if not result(s,w).exists()]
    print('missing',missing,flush=True)
    return int(bool(missing))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--case',nargs=2)
    group.add_argument('--gpus',nargs='+')
    parser.add_argument('--steps',nargs='+',type=int,choices=STEPS,default=STEPS)
    parser.add_argument('--works',nargs='+')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with ev.RunActivityLock(BASE/'policy'):
        if args.case:
            name, work=args.case
            ev.OUT=OUT
            ev.launch(argparse.Namespace(name=name,mode='standard',condition='nominal',
                                         works=[work],render=False))
        else:
            with (OUT/'.comparison.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                sys.exit(run(args.gpus,args.steps,args.works))
