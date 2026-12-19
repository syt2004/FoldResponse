"""Summarize policy-command corrections without claiming causal percentages."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def analyze(run):
    run = Path(run)
    report = json.loads((run / 'report.json').read_text())
    if report.get('diagnostic') or report.get('policy_ablation'):
        raise ValueError('Ablations must be compared separately with their normal baseline')
    rows = json.loads((run / 'sampled_controls.json').read_text())
    proposed = np.asarray([row['proposed_policy_action'] for row in rows])
    applied = np.asarray([row['action'] for row in rows])
    operations = np.asarray([row['operation'] for row in rows])
    groups = {}
    for name, channels in {
        'wrist_translation': [0, 1, 2, 28, 29, 30],
        'wrist_rotation': [3, 4, 5, 31, 32, 33],
        'fingers': list(range(6, 28)) + list(range(34, 56)),
    }.items():
        groups[name] = {}
        for op in [None, *sorted(set(operations))]:
            selected = np.ones(len(rows), dtype=bool) if op is None else operations == op
            before, after = proposed[selected][:, channels], applied[selected][:, channels]
            delta = after - before
            groups[name]['all' if op is None else str(op)] = dict(
                samples=int(selected.sum()),
                unchanged_sample_fraction=float(np.mean(np.max(abs(delta), axis=1) < 1e-6)),
                correction_L1_over_proposed_L1=float(abs(delta).sum() / max(abs(before).sum(), 1e-9)))
    turns = {}
    path = run / 'assistance_events.json'
    for event in json.loads(path.read_text()) if path.exists() else []:
        angle = event.get('config', {}).get('reference_turn_angle_rad')
        if angle is not None:
            turns[event['operation']] = float(abs(angle))
    terminal = []
    path = run / 'terminal_feedback_events.json'
    for event in json.loads(path.read_text()) if path.exists() else []:
        if event['event'] == 'terminal_feedback_begin':
            angle = float(abs(event['signed_angle_rad']))
            turn = turns.get(event['operation'])
            terminal.append(dict(operation=event['operation'], step=event['step'],
                remaining_angle_degrees=float(np.rad2deg(angle)),
                reference_turn_degrees=None if turn is None else float(np.rad2deg(turn)),
                remaining_over_reference_turn=None if not turn else angle / turn,
                moving_error_m=event['moving_error_m']))
    return dict(work=report['work'], policy_sha256=report['policy_sha256'],
        execution_source_sha256=report.get('execution_source_sha256'),
        report_sha256=hashlib.sha256((run / 'report.json').read_bytes()).hexdigest(),
        completed=report['completed'], groups=groups, terminal_feedback_entries=terminal,
        scope='Sampled decoded policy commands versus final execution commands. These ratios '
              'are NOT percentages of decision authority. Goal-conditioned paper shape support '
              'is separate from hand-command corrections and remains substantial.',
        authority_acceptance='Requires stage-specific interpretation; no automatic majority/pass label')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    result = analyze(args.run)
    path = args.run / 'model_command_audit.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(path=str(path), work=result['work'], completed=result['completed'],
                         terminal_feedback_entries=result['terminal_feedback_entries'])))
