"""Audit decoded model finger targets before actual grasp transitions.

This is observational evidence of model intent, not a causal authority score.
Use the execution pad-gap definition for release instead of an unrelated
joint-angle threshold. Capture can still need calibrated contact assistance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fold_env.hand_kinematics import HandKinematics


def audit(run):
    report = json.loads((run / 'report.json').read_text())
    rows = json.loads((run / 'sampled_controls.json').read_text())
    events = json.loads((run / 'actual_grasp_events.json').read_text())
    calibration = json.loads((ROOT / 'configs/grasp/shared_policy_pinch_calibration_v1.json').read_text())
    markers = json.loads((ROOT / 'configs/grasp/assist_pad_markers.json').read_text())
    hands = {s: HandKinematics(ROOT / 'outputs/validation/sharpa_dynamics' / s)
             for s in ('left', 'right')}
    dt = report['simulation_dt']
    steps = np.asarray([r['step'] for r in rows])
    previous = dict(left=0, right=0)
    checks = []
    for event in events:
        for side, offset in [('left', 0), ('right', 38)]:
            before, after = previous[side], event[side]
            previous[side] = after
            if bool(before) == bool(after):
                continue
            phase = 'capture' if after else 'release'
            selected = np.flatnonzero((steps <= event['step']) &
                                     (steps >= event['step'] - 1. / dt))
            evidence = []
            for i in selected:
                row = rows[i]
                if row['operation'] != event['operation']:
                    continue
                q = np.asarray(row['intended_policy_command'])[offset + 16:offset + 38]
                poses = hands[side].fk(q, np.eye(4))
                points = [(poses[m['body']] @ np.r_[m['point'], 1])[:3]
                          for m in markers[side]]
                normals = [poses[m['body'], :3, :3] @ m['normal']
                           for m in markers[side]]
                gap = float((points[1] - points[0]) @ normals[0])
                opposed = bool(normals[0] @ normals[1] < -.5)
                closed = np.asarray(calibration['closed_joint_radians'][side])
                diff = q[calibration['joint_indices']] - closed
                evidence.append(dict(step=row['step'], gap_m=gap, opposed=opposed,
                    release_requested=bool(gap >= report['grasp_assist']['release_gap_m'] or not opposed),
                    closed_pose_error_degrees=float(np.rad2deg(abs(diff).max())),
                    opening_from_closed_degrees=float(np.rad2deg((-diff).max()))))
            checks.append(dict(step=event['step'], operation=event['operation'], side=side,
                event=phase, preceding_samples=len(evidence),
                decoded_release_request_seen=any(x['release_requested'] for x in evidence),
                best_closed_pose_error_degrees=min((x['closed_pose_error_degrees'] for x in evidence), default=None),
                largest_opening_from_closed_degrees=max((x['opening_from_closed_degrees'] for x in evidence), default=None),
                maximum_decoded_pad_gap_m=max((x['gap_m'] for x in evidence), default=None),
                samples=evidence))
    releases = [c for c in checks if c['event'] == 'release']
    result = dict(work=report['work'], window_seconds=1.,
        policy_sha256=report['policy_sha256'],
        report_sha256=hashlib.sha256((run / 'report.json').read_bytes()).hexdigest(),
        scope='Decoded model joint targets before actual attachment transitions. Official FK and '
              'execution pad-gap/opposition criteria identify release intent. Capture pose distances '
              'are continuous evidence, not pass thresholds. Assistance can still correct capture '
              'and delay release. This audit does not establish decision-majority or causality.',
        supersedes='Earlier provisional8degreejoint-threshold release check; release uses pad geometry.',
        captures=sum(c['event'] == 'capture' for c in checks), releases=len(releases),
        releases_with_decoded_request=sum(c['decoded_release_request_seen'] for c in releases),
        releases_without_decoded_request=[c for c in releases if not c['decoded_release_request_seen']],
        checks=checks)
    output = run / 'grasp_release_policy_intent_audit.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('work', 'captures', 'releases', 'releases_with_decoded_request')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    for run in parser.parse_args().runs:
        audit(run)
