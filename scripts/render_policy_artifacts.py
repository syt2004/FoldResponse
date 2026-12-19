"""Prepare Newton video, keyframes and audits; never grant visual acceptance."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--fps', type=int, default=10,
                        help='Review video frame rate; physical timeline and recordings are preserved')
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error('--fps must be positive')
    run = args.run.resolve()
    report = json.loads((run / 'report.json').read_text())
    if not report.get('completed') or report.get('failure') or report.get('diagnostic'):
        raise ValueError('Require a completed fresh full rollout')
    if report.get('handoff_resume'):
        raise ValueError('A suffix is not a full-work video')
    status = dict(status='rendering', visual_reviewed=False, commands=[])
    status_file = run / 'artifact_status.json'

    def save():
        temporary = status_file.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(status_file)

    def execute(command, log_name):
        with (run / log_name).open('w') as log:
            result = subprocess.run([str(x) for x in command], cwd=ROOT,
                                    stdout=log, stderr=subprocess.STDOUT)
        status['commands'].append(dict(command=[str(x) for x in command],
                                       log=str(run / log_name), returncode=result.returncode))
        save()
        if result.returncode:
            status['status'] = 'failed'
            save()
            raise RuntimeError('Artifact command failed; inspect ' + str(run / log_name))

    save()
    viewer = [ROOT / '.venv/bin/python', ROOT / 'scripts/view_uipc_hands.py', run,
              '--mesh-device', 'cuda:0']
    execute(viewer + ['--top', '--center-paper', '--output', run / 'final_top.png'],
            'final_top.png.log')
    execute(viewer + ['--video', '--wide', '--camera-height-offset', '.2',
                     '--fps', args.fps, '--output', run / 'replay.mp4'], 'replay.mp4.log')
    python = ROOT / '.venv-learn/bin/python'
    execute([python, ROOT / 'scripts/prepare_policy_video_review.py', run,
             '--video', run / 'replay.mp4', '--output', run / 'video_review'],
            'prepare_video_review.log')
    for script in ['analyze_policy_contribution.py', 'audit_policy_grasp_intent.py',
                   'audit_policy_motion_budget.py']:
        execute([python, ROOT / 'scripts' / script, run], script + '.log')
    status['status'] = 'awaiting_visual_review'
    save()
    print(json.dumps(dict(run=str(run), status=status['status'])), flush=True)


if __name__ == '__main__':
    main()
