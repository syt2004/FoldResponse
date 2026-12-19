"""Train one shared policy with an independent world pretrain and fixed 100k budget."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('FOLD_RUN_DIR', 'outputs/fold_response_100k'))
RUN = OUT/'policy'
STAGES = [
    (6000, 'fold_response_v1', 1000, []),
    (12000, 'fold_response_hard_v1', 2000, [9000]),
    (100000, 'fold_response_policy_distill_v1', 5000, [14000]),
]


def read(path):
    return json.loads(path.read_text())


def main(resume):
    if Path.cwd() != ROOT:
        raise RuntimeError('Run from the project root')
    if not read(OUT/'world/best.json')['action_effective']:
        raise RuntimeError('World pretraining did not pass action intervention checks')
    RUN.mkdir(exist_ok=True)
    latest = RUN/'latest.pt'
    if not resume and (latest.exists() or (RUN/'run.json').exists()):
        raise RuntimeError('Existing policy run, use --resume')
    if not resume:
        (OUT/'policy_start.json').write_text(json.dumps({'started': time.time()})+'\n')
    step = 0
    if resume:
        import torch
        step = torch.load(latest, map_location='cpu', weights_only=False, mmap=True)['step']
    for target, name, interval, extra in STAGES:
        if step >= target:
            continue
        cfg = read(ROOT/'configs'/(name+'.json'))
        cfg['material_response']['encoder'] = str(OUT/'world/encoder.pt')
        cfg.update(archive_validations=True, fixed_step_budget=True, cuda_augmentation_graph=True,
                   validation_every=interval, additional_validation_steps=extra,
                   checkpoint_every=1000, evaluation_every=0)
        cfg['offline_convergence'].update(patience_reviews=4, factor=0.5)
        path = OUT/f'config_{target}.json'
        if path.exists() and read(path)!=cfg:
            raise RuntimeError('Configuration changed during continuation')
        path.write_text(json.dumps(cfg,indent=2)+'\n')
        command = [sys.executable,'-u','scripts/train_shared_diffusion.py','--config',path,
                   '--output',RUN,'--steps',str(target)]
        if step:
            command.extend(['--resume', latest])
        if step == 12000:
            command.append('--reset-offline-patience')
        print('Training',step,'to',target,flush=True)
        subprocess.run(command, check=True)
        result = read(RUN/'training_exit.json')
        if result['step'] != target or result['status'] != 'step_budget_complete':
            raise RuntimeError(f'Policy ended before target: {result}')
        (OUT/f'run_{target}.json').write_text((RUN/'run.json').read_text())
        step = target
    print('Completed',step,read(RUN/'best.json')['winners'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    main(parser.parse_args().resume)
