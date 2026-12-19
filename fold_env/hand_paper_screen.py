"""Saved-pose crossing checks and conservative reuse of identical native prefixes."""
import copy
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from fold_env.mesh_crossings import strict_triangle_crossings
from fold_env.training_phase import checkpoint_digest as file_digest
from fold_env.scene_layout import recorded_floor_height

ROOT = Path(__file__).resolve().parents[1]
EPSILON_M = 1e-6
PASSED_STATUS = 'no_crossing_in_sampled_surfaces_inconclusive'


def floor_context(run):
    """Bind the actual selected height as well as the declared physical floor."""
    run = Path(run)
    floor = None
    for path in (run/'episode/episode.json', run/'report.json'):
        if path.exists():
            meta = json.loads(path.read_text())
            assist = meta.get('grasp_assist') or meta.get('effective_grasp_assist') or {}
            if assist.get('hand_floor'):
                floor = assist['hand_floor']
                break
    return dict(height_m=recorded_floor_height(run), declared_contract=floor)


def screen_context(hand_root, floor):
    """Fingerprint inputs absent from the original trajectory-only reports."""
    hand_root = Path(hand_root).resolve()
    assets = [hand_root/(side+extension) for side in ('left', 'right') for extension in ('.json', '.npz')]
    algorithms = [ROOT/'scripts/screen_hand_paper_crossings.py', Path(__file__).resolve(),
                  ROOT/'fold_env/mesh_crossings.py', ROOT/'fold_env/hand_kinematics.py',
                  ROOT/'fold_env/scene_layout.py']
    return dict(version='native_prefix_surface_screen_v1', epsilon_m=EPSILON_M,
        numpy_version=np.__version__, floor=floor,
        hand_asset_hashes={str(path): file_digest(path) for path in assets},
        algorithm_hashes={str(path): file_digest(path) for path in algorithms})


def screen_frame(index, times, transforms, paper, faces, hands, floor_height):
    points = paper[index+1]
    triangles = points[faces]
    plo, phi = triangles.min(1), triangles.max(1)
    hits, clearances = [], {side: float('inf') for side in hands}
    for side, hand in hands.items():
        for body, meta in enumerate(hand.meta['bodies']):
            f = hand.data[f'body{body}_faces']
            v = hand.data[f'body{body}_vertices']
            if not len(f):
                continue
            transform = transforms[side][index, body]
            world = v@transform[:3, :3].T+transform[:3, 3]
            clearances[side] = min(clearances[side], float(world[:, 1].min()-floor_height))
            selected = np.flatnonzero((plo <= world.max(0)).all(1) & (phi >= world.min(0)).all(1))
            if not len(selected):
                continue
            pairs = strict_triangle_crossings(triangles[selected], world[f], epsilon=EPSILON_M)
            if len(pairs):
                hits.append(dict(side=side, body=meta['name'], triangle_pairs=len(pairs),
                    examples=[dict(paper_triangle=int(selected[i]), hand_triangle=int(j)) for i, j in pairs[:8]]))
    return dict(index=index, physical_time_seconds=float(times[index]), crossings=hits,
                hand_floor_height_m=floor_height, minimum_hand_floor_clearance_m=clearances)


def identical_prefix_rows(run, times, transforms, paper, faces, context):
    """Return verified source rows or a reason to perform the complete screen.

    No approximation, nearest-time lookup or prefix shortening is allowed. An
    extra checkpoint-boundary pose not present in the source is screened fresh.
    Legacy reports without mesh/algorithm fingerprints are deliberately ineligible.
    """
    run = Path(run).resolve()
    fallback = dict(requested=True, used=False, reused_rows=0)
    try:
        meta_path = run/'episode/episode.json'
        meta = json.loads(meta_path.read_text())
        resume = meta.get('native_resume')
        if not resume or not isinstance(resume.get('prefix_frames'), int) or resume['prefix_frames'] <= 0:
            raise ValueError('No positive native prefix is declared')
        source = Path(resume['source_run']).resolve()
        if source == run:
            raise ValueError('Native source is the current run')
        source_meta_path = source/'episode/episode.json'
        if file_digest(source_meta_path) != resume['source_metadata_sha256']:
            raise ValueError('Native source metadata binding changed')
        source_meta = json.loads(source_meta_path.read_text())
        if source_meta['task'] != meta['task']:
            raise ValueError('Native source belongs to another work')
        dt = source_meta['dt']
        if not np.isfinite(dt) or dt <= 0 or meta['dt'] != dt:
            raise ValueError('Native source timing differs')
        report_path = source/'hand_paper_crossings.json'
        report = json.loads(report_path.read_text())
        if (Path(report['source_run']).resolve() != source or report['status'] != PASSED_STATUS
                or report['epsilon_m'] != EPSILON_M or report.get('all_recorded_frames') is not True):
            raise ValueError('Source lacks a passing all-recorded-frame report')
        if report.get('screen_context') != context or floor_context(source) != context['floor']:
            raise ValueError('Source mesh/algorithm/floor fingerprints are missing or differ')
        hashes = {str(Path(key).resolve()): value for key, value in report['source_hashes'].items()}
        for name in ('trajectory.npz', 'paper_trajectory.npz'):
            if hashes.get(str(source/name)) != file_digest(source/name):
                raise ValueError('Source screen geometry binding changed')
        with np.load(source/'trajectory.npz') as archive:
            source_times = archive['timestamps']
            source_transforms = {side: archive[side] for side in ('left', 'right')}
        if (not len(times) or not len(source_times) or not np.isfinite(times).all()
                or not np.isfinite(source_times).all() or (np.diff(times) <= 0).any()
                or (np.diff(source_times) <= 0).any()):
            raise ValueError('Saved times must be finite and strictly increasing')
        rows = report['rows']
        if len(rows) != len(source_times):
            raise ValueError('Source report does not cover every recorded frame')
        for index, row in enumerate(rows):
            clearance = row.get('minimum_hand_floor_clearance_m', {})
            if (row['index'] != index or row['physical_time_seconds'] != float(source_times[index])
                    or row['crossings'] != [] or row.get('hand_floor_height_m') != context['floor']['height_m']
                    or set(clearance) != {'left', 'right'}
                    or any(not np.isfinite(value) or value < -EPSILON_M for value in clearance.values())):
                raise ValueError('Source report has a missing, failed or inconsistent saved pose')
        cutoff = resume['prefix_frames']*dt
        count = int(np.searchsorted(source_times, cutoff, side='right'))
        if not count or count > len(times):
            raise ValueError('Native prefix has no matching saved poses')
        if source_times.dtype != times.dtype or not np.array_equal(source_times[:count], times[:count]):
            raise ValueError('Native prefix timestamps differ')
        for side in ('left', 'right'):
            before, after = source_transforms[side], transforms[side]
            if (len(before) != len(source_times) or len(after) != len(times) or before.dtype != after.dtype
                    or before.shape[1:] != after.shape[1:]
                    or not np.array_equal(before[:count], after[:count])):
                raise ValueError('Native prefix hand transforms differ: '+side)
        with np.load(source/'paper_trajectory.npz') as archive:
            source_faces, positions = archive['triangles'], archive['positions']
        if (source_faces.dtype != faces.dtype or not np.array_equal(source_faces, faces)
                or len(positions) != len(source_times)+1 or positions.dtype != paper.dtype
                or positions.shape[1:] != paper.shape[1:]
                or not np.array_equal(positions[:count+1], paper[:count+1])):
            raise ValueError('Native prefix paper positions/topology differ')
        if (not np.isfinite(paper[:count+1]).all()
                or any(not np.isfinite(transforms[side][:count]).all() for side in ('left', 'right'))):
            raise ValueError('Native prefix has nonfinite geometry')
        provenance = dict(requested=True, used=True, reused_rows=count,
            source_run=str(source), source_report=str(report_path), source_report_sha256=file_digest(report_path),
            source_geometry_hashes=hashes, source_metadata_sha256=file_digest(source_meta_path),
            target_metadata_sha256=file_digest(meta_path), native_prefix_frames=resume['prefix_frames'],
            native_boundary_time_seconds=cutoff, source_row_range=[0, count], target_row_range=[0, count],
            equality='Exact dtype/shape/value comparison of timestamps, both hand transforms, paper positions including rest frame, and triangles',
            matching_screen_context=context,
            fresh_suffix_start_index=count, fresh_suffix_rows=len(times)-count)
        return copy.deepcopy(rows[:count]), provenance
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, BadZipFile) as error:
        return [], dict(fallback, reason=str(error))
