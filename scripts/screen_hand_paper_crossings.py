"""Screen synchronized saved Newton mesh poses for strict hand-paper surface crossings.

A detected crossing rejects that sampled pose. No crossings is inconclusive:
this screen does not certify solid containment, coplanar overlap or swept motion.
"""
import argparse
import datetime
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fold_env.hand_kinematics import HandKinematics
from fold_env.hand_paper_screen import (
    EPSILON_M, PASSED_STATUS, floor_context, screen_context, screen_frame, identical_prefix_rows)
from fold_env.training_phase import checkpoint_digest as file_digest


def screen(run, *, all_recorded_frames=False, requested_times=None, reuse_native_prefix=False,
           hand_root=None, on_row=None):
    if all_recorded_frames == (requested_times is not None):
        raise ValueError('Choose all recorded frames or explicit times')
    if reuse_native_prefix and not all_recorded_frames:
        raise ValueError('Native prefix reuse requires --all-recorded-frames')
    run = Path(run).resolve()
    hand_root = Path(hand_root or ROOT/'outputs/validation/sharpa_dynamics')
    with np.load(run/'trajectory.npz') as archive:
        times = archive['timestamps']
        transforms = {side: archive[side] for side in ('left', 'right')}
    with np.load(run/'paper_trajectory.npz') as archive:
        paper, faces = archive['positions'], archive['triangles']
    if len(paper) != len(times)+1:
        raise ValueError('Expected one rest frame followed by synchronized paper frames')
    hands = {side: HandKinematics(hand_root/side) for side in transforms}
    floor = floor_context(run)
    context = screen_context(hand_root, floor)
    rows, reuse = [], dict(requested=False, used=False, reused_rows=0)
    if reuse_native_prefix:
        rows, reuse = identical_prefix_rows(run, times, transforms, paper, faces, context)
    indices = (list(range(len(rows), len(times))) if all_recorded_frames
               else sorted({int(abs(times-t).argmin()) for t in requested_times}))
    if on_row:
        for row in rows:
            on_row(row)
    for index in indices:
        row = screen_frame(index, times, transforms, paper, faces, hands, floor['height_m'])
        rows.append(row)
        if on_row:
            on_row(row)
    return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), source_run=str(run),
        status='crossing_detected' if any(row['crossings'] for row in rows) else PASSED_STATUS,
        clearance_certified=False, epsilon_m=EPSILON_M, rows=rows,
        source_hashes={str(run/name): file_digest(run/name) for name in ('trajectory.npz', 'paper_trajectory.npz')},
        screen_context=context, all_recorded_frames=all_recorded_frames, native_prefix_reuse=reuse,
        scope=__doc__, training_started=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    frames = parser.add_mutually_exclusive_group(required=True)
    frames.add_argument('--times', type=float, nargs='+')
    frames.add_argument('--all-recorded-frames', action='store_true')
    parser.add_argument('--reuse-native-prefix', action='store_true',
        help='Opt in to exact native-prefix reuse from a passing source with matching mesh/algorithm fingerprints; otherwise screen all frames')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.reuse_native_prefix and not args.all_recorded_frames:
        parser.error('--reuse-native-prefix requires --all-recorded-frames')
    result = screen(args.run, all_recorded_frames=args.all_recorded_frames, requested_times=args.times,
                    reuse_native_prefix=args.reuse_native_prefix,
                    on_row=lambda row: print(json.dumps(row), flush=True))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
