"""Native Newton rendering of recorded full-hand IPC body transforms."""

import faulthandler

# Keep fatal-error diagnostics without dumping stacks during ordinary long exports.
faulthandler.enable()

import argparse
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pyglet

pyglet.options["headless"] = True
import newton
import newton.viewer
import warp as wp
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fold_env.visualization import PAPER_COLOR, configure_viewer
from fold_env.scene_layout import recorded_floor_height

parser = argparse.ArgumentParser()
parser.add_argument("directory")
parser.add_argument("--frame", type=int, default=-1)
parser.add_argument("--output")
parser.add_argument("--checkpoint", action="store_true", help="Render saved diagnostic checkpoint arrays")
parser.add_argument("--preview", action="store_true", help="Render a collector's latest physical preview")
camera = parser.add_mutually_exclusive_group()
camera.add_argument("--wide", action="store_true", help="Keep raised hands and upright paper in frame")
camera.add_argument("--top", action="store_true", help="Inspect the actual paper outline from above")
parser.add_argument("--center-paper", action="store_true",
                    help="Center a still camera on the recorded paper instead of the initial origin")
parser.add_argument("--camera-height-offset", type=float, default=0.,
                    help="Move only the fixed camera vertically in metres, e.g. to include a raised flip")
parser.add_argument("--paper-only", action="store_true", help="Hide hand meshes for a labelled paper-shape inspection")
parser.add_argument("--video", action="store_true", help="Export timestamped recorded states as an MP4 using Newton")
parser.add_argument("--fps", type=int, default=10)
parser.add_argument("--end-time", type=float, help="Stop video at this recorded physical time in seconds")
parser.add_argument("--mesh-device", choices=("cpu", "cuda:0"), default="cpu",
                    help="Warp mesh/readback buffers only; OpenGL rendering and recorded physics are unchanged")
args = parser.parse_args()
if not np.isfinite(args.camera_height_offset):
    parser.error('Camera height offset must be finite')
out = ROOT / args.directory
execution_path = out/'execution.json'
simulation_mode = (json.loads(execution_path.read_text()).get('simulation_mode', 'native_contact_dynamics')
                   if execution_path.exists() else 'native_contact_dynamics')
floor_height=recorded_floor_height(out)
if args.checkpoint and args.preview:
    parser.error('Choose checkpoint or preview, not both')
if args.video and (args.checkpoint or args.preview or args.fps <= 0):
    parser.error('Video requires a completed recording with timestamps and positive fps')
if args.center_paper and args.video:
    parser.error('Paper-centered camera currently supports still images only')
prefix = "preview_" if args.preview else "checkpoint_" if args.checkpoint else ""


def load_snapshot(path):
    # Eagerly load bytes before the slow GL setup; a live writer may replace/truncate
    # its checkpoint. Never keep a lazy ZipFile open against a changing file.
    for attempt in range(12):
        try:
            with np.load(io.BytesIO(path.read_bytes())) as archive:
                return {k: archive[k] for k in archive.files}
        except (zipfile.BadZipFile, EOFError, ValueError):
            if attempt == 11:
                raise
            time.sleep(.2)


transforms = load_snapshot(out / (prefix + "trajectory.npz"))
paper_path = out / (prefix + "paper_trajectory.npz")
paper = load_snapshot(paper_path) if paper_path.exists() else None
if args.preview and paper is not None and 'physical_step' in transforms and 'physical_step' in paper:
    for attempt in range(12):
        if int(transforms['physical_step'])==int(paper['physical_step']):break
        time.sleep(.2)
        transforms=load_snapshot(out/(prefix+'trajectory.npz'))
        paper=load_snapshot(paper_path)
    else:
        raise RuntimeError('Live hand and paper snapshots have different physical step stamps')
if (args.checkpoint or args.preview) and paper is not None and args.frame < 0:
    args.frame = min(len(transforms['left']), len(transforms['right']), len(paper['positions'])-1)-1
wp.init()
viewer = newton.viewer.ViewerGL(headless=True, width=1280, height=900)
print("Viewer created", flush=True)
viewer.set_model(newton.ModelBuilder().finalize(device=args.mesh_device))
print("Model set", flush=True)
configure_viewer(viewer, args.mesh_device)
print("Lighting configured", flush=True)
camera_offset = np.zeros(3)
if args.center_paper:
    if paper is None:
        parser.error('Paper-centered camera requires recorded paper geometry')
    paper_index = args.frame if args.frame < 0 else args.frame + 1
    points = paper['positions'][paper_index]
    center = .5 * (points.min(axis=0) + points.max(axis=0))
    # Same world-to-Newton mapping as the meshes, relative to the original
    # paper plane. Only move the camera; recorded states remain unchanged.
    camera_offset = center[[0, 2, 1]] * [1., -1., 1.]
camera_offset[2] += args.camera_height_offset
if args.top:
    viewer.set_camera(pos=tuple(np.array([0., .02, 1.1]) + camera_offset), pitch=-89, yaw=270)
elif args.wide:
    viewer.set_camera(pos=tuple(np.array([1.05, -1.12, 0.83]) + camera_offset), pitch=-22, yaw=132)
else:
    viewer.set_camera(pos=tuple(np.array([0.75, -0.8, 0.65]) + camera_offset), pitch=-32, yaw=132)
hand_geometry = []


def to_newton(vertices):
    q = vertices[:, [0, 2, 1]].copy()
    q[:, 1] *= -1
    q[:, 2] -= floor_height
    return q


for side in ("left", "right"):
    source = ROOT / "outputs/validation/sharpa_dynamics" / side
    meta = json.loads(source.with_suffix(".json").read_text())
    data = np.load(source.with_suffix(".npz"))
    for index, body in enumerate(meta["bodies"]):
        faces = data[f"body{index}_faces"]
        if not len(faces):
            continue
        hand_geometry.append((side, index, body["name"], data[f"body{index}_vertices"].copy(), faces.copy()))


def meshes_at(frame):
    meshes = []
    for side, index, name, vertices, faces in ([] if args.paper_only else hand_geometry):
        tf = transforms[side][frame, index]
        meshes.append((side+name, to_newton(vertices @ tf[:3, :3].T + tf[:3, 3]),
                       faces, (0.42, 0.46, 0.5)))
    if paper is not None:
        # Collector stores one extra initial paper row; paired states remain exact.
        index = frame if frame < 0 else frame + 1
        q = to_newton(paper['positions'][index])
        faces = paper['triangles']
        meshes.append(('paper', np.concatenate((q, q)),
                       np.concatenate((faces, faces[:, ::-1]+len(q))), PAPER_COLOR))
    return meshes


def render(frame, clock_time):
    viewer.begin_frame(clock_time)
    for name, vertices, faces, color in meshes_at(frame):
        viewer.log_mesh(name, points=wp.array(vertices, dtype=wp.vec3, device=args.mesh_device),
                        indices=wp.array(faces.reshape(-1), dtype=wp.int32, device=args.mesh_device),
                        color=color, roughness=0.65)
    viewer.end_frame()


print("Meshes prepared", flush=True)
image_path = Path(args.output) if args.output else out / ('newton_hands.mp4' if args.video else 'newton_hands.png')
image_path.parent.mkdir(parents=True, exist_ok=True)
if args.video:
    times = transforms.get('timestamps')
    if times is None:times = load_snapshot(out/'times.npz')['time']
    if len(times) != len(transforms['left']) or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError('Recorded timestamps must match hand states and be ordered')
    end = times[-1] if args.end_time is None else min(args.end_time, times[-1])
    if end <= times[0]:
        raise ValueError('Video must include a positive physical duration')
    display_times = np.arange(times[0], end+1e-9, 1/args.fps)
    indices = np.searchsorted(times, display_times, side='right')-1
    # Select real saved states without interpolating paper geometry.
    for warmup in range(3):
        render(int(indices[0]), warmup/60)
    with subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-threads', '1',
                           '-filter_threads', '1', '-filter_complex_threads', '1', '-f', 'rawvideo',
                           '-pix_fmt', 'rgb24', '-s', '1280x900', '-r', str(args.fps),
                           '-i', '-', '-an', '-c:v', 'libx264', '-threads', '1', '-crf', '20',
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(image_path)],
                          stdin=subprocess.PIPE) as encoder:
        try:
            for encoded, (index, stamp) in enumerate(zip(indices, display_times), 1):
                render(int(index), float(stamp-times[0]))
                pixels = np.ascontiguousarray(viewer.get_frame().numpy()[:, :, :3])
                encoder.stdin.write(pixels.tobytes())
                if encoded % 100 == 0 or encoded == len(indices):
                    print(json.dumps(dict(encoded_frames=encoded, total_frames=len(indices),
                                          physical_time=float(stamp), mesh_device=args.mesh_device)), flush=True)
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError('Video encoder failed')
    image_path.with_suffix('.json').write_text(json.dumps(dict(
        source=str(out), renderer='Newton ViewerGL', fps=args.fps, mesh_device=args.mesh_device,
        paper_only=args.paper_only, paper_color_rgb=PAPER_COLOR,
        camera_height_offset_m=args.camera_height_offset,
        recorded_state_indices=indices.tolist(), display_physical_times=display_times.tolist(),
        simulation_mode=simulation_mode,
        scope=('Rendered recorded simplified assisted-policy states; not full contact dynamics'
               if simulation_mode=='kinematic_assisted_demo_v1' else
               'Rendered recorded physical states; no interpolation or success claim')), indent=2)+'\n')
else:
    for frame in range(3):
        render(args.frame, frame/60)
    Image.fromarray(viewer.get_frame().numpy()).save(image_path)
viewer.close()
faulthandler.cancel_dump_traceback_later()
print(image_path)
