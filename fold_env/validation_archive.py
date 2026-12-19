"""Keep every reviewed policy and publish the exact minima independently of LR patience."""
import json
import math
import os
from pathlib import Path


def archive_review(output, record, save, distilled):
    output = Path(output)
    step = record['step']
    score = float(record['selection_score'])
    wrist = float(record['forecast']['valid']['overall']['executed_wrist_position_cm']['mean'])
    if step == 0 or not all(map(math.isfinite, (score, wrist))):
        return
    index = output/'best.json'
    entries = json.loads(index.read_text())['reviews'] if index.exists() else []
    name = f'step_{step:07d}.pt'
    if entries and entries[-1]['step'] >= step:
        raise ValueError('Refusing to overwrite an archived review')
    save(step, name)
    entries.append(dict(step=step, file=name, selection_score=score, validation_loss=record['validation_loss'],
                        wrist_mm=10*wrist, distilled=distilled))
    winners = {'best.pt': min(entries, key=lambda e:e['selection_score']),
               'best_wrist.pt': min(entries, key=lambda e:e['wrist_mm'])}
    corrected = [e for e in entries if e['distilled']]
    if corrected:
        winners['best_distilled.pt'] = min(corrected, key=lambda e:e['selection_score'])
    for target, winner in winners.items():
        source = output/winner['file']
        if (output/target).exists() and os.path.samefile(source, output/target):
            continue
        tmp = output/(target+f'.{os.getpid()}.tmp')
        os.link(source, tmp)
        tmp.replace(output/target)
    tmp = index.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(winners=winners, reviews=entries), indent=2, allow_nan=False)+'\n')
    tmp.replace(index)
