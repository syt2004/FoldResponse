"""Select recorded pinch/motion/release/open frames for a complete policy rollout.

Uses actual grasp observations and Newton video timestamps. This only prepares
human review; it never accepts a work, changes a policy, or runs physics.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw


def prepare(run, video, output):
    run, video, output = run.resolve(), video.resolve(), output.resolve()
    report_path = run / 'report.json'
    report = json.loads(report_path.read_text())
    operations = report['operation_reports']
    if (report.get('completed') is not True or report.get('failure') is not None
            or report.get('handoff_resume') or report.get('diagnostic')
            or [op['operation'] for op in operations]
            != list(range(report['operation_index'] + 1))):
        raise ValueError('Requires a complete fresh rollout, not a suffix or stopped diagnostic')
    render_path = video.with_suffix('.json')
    render = json.loads(render_path.read_text())
    if (Path(render['source']).resolve() != run
            or render['renderer'] != 'Newton ViewerGL' or render.get('paper_only')):
        raise ValueError('Requires this rollout\'s Newton video with both hands visible')
    times = np.asarray(render['display_physical_times'], dtype=float)
    dt = float(report.get('simulation_dt', report['actual_scene_args']['dt']))
    tolerance = 1 / render['fps'] + 1e-6
    if (len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or times[0] > tolerance or times[-1] < report['steps'] * dt - tolerance):
        raise ValueError('Video does not cover the complete recorded physical duration')
    controls = json.loads((run / 'sampled_controls.json').read_text())
    rows = []
    for operation in operations:
        samples = [row for row in controls if row['operation'] == operation['operation']]
        held = [row for row in samples if any(row['actual_grasps'].values())]
        if not held or not operation.get('grasp_seen'):
            raise ValueError('Operation lacks observed actual grasp evidence')
        released = next((row for row in samples if row['step'] > held[-1]['step']
                         and not any(row['actual_grasps'].values())), None)
        if released is None:
            raise ValueError('Operation lacks a recorded release after its last grasp')
        targets = [('pinch', held[len(held) // 10]['step']),
                   ('motion', held[len(held) // 2]['step']),
                   ('released', released['step']),
                   ('operation_end', operation['step'])]
        for phase, step in targets:
            index = int(np.argmin(abs(times - step * dt)))
            if abs(times[index] - step * dt) > tolerance:
                raise ValueError('Video cannot resolve a selected physical event')
            rows.append(dict(operation=operation['operation'], phase=phase,
                             physical_step=step, video_frame=index,
                             physical_time_seconds=float(times[index])))
    output.mkdir(parents=True, exist_ok=False)
    indices = sorted({row['video_frame'] for row in rows})
    selection = '+'.join('eq(n\\,%d)' % index for index in indices)
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-threads', '1',
                    '-filter_threads', '1', '-i', str(video),
                    '-vf', 'select=' + selection, '-vsync', 'vfr',
                    str(output / 'frame_%04d.png')], check=True)
    paths = {index: output / f'frame_{i+1:04d}.png' for i, index in enumerate(indices)}
    if any(not path.exists() for path in paths.values()):
        raise ValueError('Video ended before all selected frames could be extracted')
    for row in rows:
        row['image'] = str(paths[row['video_frame']])
    sheets = []
    for offset in range(0, len(rows), 4):
        sheet = Image.new('RGB', (1280, 960), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(rows[offset:offset+4]):
            with Image.open(row['image']) as source:
                frame = source.copy()
            frame.thumbnail((640, 450))
            x, y = i % 2 * 640, i // 2 * 480
            sheet.paste(frame, (x, y+28))
            draw.text((x+8, y+6), f"Op {row['operation']} {row['phase']} "
                      f"t={row['physical_time_seconds']:.2f}s", fill='black')
        path = output / f'sheet_{offset//4+1:02d}.png'
        sheet.save(path)
        sheets.append(str(path))
    result = dict(source_run=str(run), video=str(video),
                  report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
                  render_metadata_sha256=hashlib.sha256(render_path.read_bytes()).hexdigest(),
                  video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                  status='awaiting_visual_review', reviewed=False, whole_work_pass=False,
                  frames=rows, sheets=sheets,
                  scope='Actual recorded states selected for human review; no automatic acceptance')
    (output / 'frames.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.run, args.video, args.output)
    print(json.dumps(dict(status=result['status'], frames=len(result['frames']),
                          sheets=result['sheets'])))
