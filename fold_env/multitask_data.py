"""Audited, whole-episode-split data for a shared state/goal fold controller.

No task identity, teacher clock, reference action, or completion label is fed
back into observations. Handoff intent is needed to disambiguate release from
continuing to hold the same geometric fold. All raw physics transitions remain.
"""
import copy
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from fold_env.tasks import FoldGoal, MaterialSampler
from fold_env.origami_task import OrigamiTask
from fold_env.scored_paper import score_profile

SCHEMA_VERSION = 'shared_fold_v1'
CONTRACT_KEYS = ('action_scale', 'workspace_bounds', 'dt', 'frame_skip', 'backend',
    'friction_velocity_threshold', 'velocity_tol', 'solver_mode', 'kp', 'kd', 'ki',
    'left_kp', 'left_kd', 'paper_strain_limits', 'native_servo',
    'native_servo_version', 'native_servo_effort_only')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def transition_content_digest(arrays):
    """NPZ container timestamps must not disguise duplicate data."""
    h = hashlib.sha256()
    for key in sorted(arrays):
        value = np.ascontiguousarray(arrays[key])
        h.update(key.encode())
        h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def load_protocol(path):
    path = Path(path)
    if digest(path) != path.with_suffix('.sha256').read_text().strip():
        raise ValueError('Frozen collection protocol hash mismatch')
    protocol = json.loads(path.read_text())
    ids = [e['id'] for e in protocol['episodes']]
    paths = [str(Path(e['source_episode']).resolve()) for e in protocol['episodes']]
    if len(set(ids)) != len(ids) or len(set(paths)) != len(paths):
        raise ValueError('Duplicate episode registration')
    if any(e['split'] not in ('train', 'valid') for e in protocol['episodes']):
        raise ValueError('Test robot traces must not enter the training export')
    return protocol


def physics_contract(meta):
    contract = {k: meta.get(k) for k in CONTRACT_KEYS}
    assist = copy.deepcopy(meta['grasp_assist'])
    # Geometry varies by task; all constitutive and assistance parameters must agree.
    for key in ('segments', 'sha256'):
        assist['scored_paper'].pop(key, None)
    contract['grasp_assist'] = assist
    return contract


def handoff_condition(operation, count):
    # [left retain, right retain, terminal, release support, minimum final hold sec].
    # In this collection the first multi-fold handoff retains the right grip.
    terminal = operation == count-1
    return np.array([0., float(operation == 0 and not terminal), float(terminal),
                     float(operation > 0 or terminal), float(terminal)], np.float32)


def pattern_feature(segments, max_segments=16):
    segments = np.asarray(segments, dtype=np.float32)
    if len(segments) > max_segments:
        raise ValueError('Crease pattern exceeds declared schema capacity')
    canonical = []
    for endpoints in segments:
        pair = sorted(tuple(float(v) for v in p) for p in endpoints)
        canonical.append(np.asarray(pair).ravel().tolist())
    result = np.zeros((max_segments, 5), np.float32)
    for i, segment in enumerate(sorted(canonical)):
        result[i] = [*segment, 1.]
    return result.ravel()


def encode_paper_history(paper):
    """Continuous circular encoding; raw records keep their signed angles."""
    paper = np.asarray(paper, np.float32)
    if paper.shape[-1] % 7:
        raise ValueError('Expected raw paper samples with xyz, velocity and one crease angle')
    points = paper.reshape(*paper.shape[:-1], -1, 7)
    encoded = np.concatenate([points[..., :6], np.sin(points[..., 6:7]),
                              np.cos(points[..., 6:7])], axis=-1)
    return encoded.reshape(*paper.shape[:-1], -1)


def augment_observation(observation, goal, sample_uv, score_segments, handoff, *, max_pattern_segments=16):
    """Same function is usable online; only the current goal and scene contract enter."""
    result = {k: np.asarray(v, np.float32) for k, v in observation.items()}
    result['paper'] = encode_paper_history(result['paper'])
    frame = np.eye(4, dtype=np.float32)
    frame[:3, :3] = goal.basis
    frame[:3, 3] = goal.origin
    result.update(goal_world_frame=frame.ravel(),
        material_uv=np.asarray(sample_uv, np.float32).ravel(),
        crease_pattern=pattern_feature(score_segments,max_segments=max_pattern_segments), handoff=np.asarray(handoff, np.float32))
    return result


def command_actions(current, following, dt, scale):
    increments = []
    for offset in (0, 38):
        w0 = current[:, offset:offset+16].reshape(-1, 4, 4)
        w1 = following[:, offset:offset+16].reshape(-1, 4, 4)
        increments.append(np.c_[w1[:, :3, 3]-w0[:, :3, 3],
            Rotation.from_matrix(w1[:, :3, :3] @ w0[:, :3, :3].transpose(0, 2, 1)).as_rotvec(),
            following[:, offset+16:offset+38]-current[:, offset+16:offset+38]])
    return np.concatenate(increments, axis=1) / (dt*np.asarray(scale))


def audit_episode(entry, task):
    path = Path(entry['source_episode'])
    meta = json.loads((path/'episode.json').read_text())
    report = json.loads((path.parent/'report.json').read_text())
    if not (meta['success'] and meta['completed'] and report['success']
            and report['complete_work_success'] and not report['failure']
            and meta['started_from_flat_paper'] and not meta['resumed_checkpoint']
            and meta.get('diagnostic_local_strain_cap') is None):
        raise ValueError('Requires a successful continuous from-flat physical episode')
    if meta['requested_folds'] != task['folds'] or meta['task'] != entry['task']:
        raise ValueError('Recorded task identity / operation count mismatch')
    if digest(meta['paper_mesh']) != digest(task['mesh']):
        raise ValueError('Recorded mesh differs from registered task')
    if meta['grasp_assist']['scored_paper'] != score_profile(task['scoring']):
        raise ValueError('Recorded crease/material profile differs from registered task')
    if 'teacher_speed' in entry:
        expected_offset=[entry['initial_hand_offset_xz_m'][0],0.,entry['initial_hand_offset_xz_m'][1]]
        if meta['teacher_speed'] != entry['teacher_speed'] or meta['initial_hand_offset_m'] != expected_offset:
            raise ValueError('Registered initial condition or speed not executed')
    with np.load(path/'transitions.npz', allow_pickle=False) as archive:
        data = {k: archive[k].copy() for k in archive.files}
    n = len(data['actions'])
    if n != meta['num_samples'] or n != report['transitions'] or any(len(v) != n for v in data.values()):
        raise ValueError('Transition count mismatch')
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError('Nonfinite transition')
    if data['actions'].shape != (n, 56) or abs(data['actions']).max() > 1+1e-7:
        raise ValueError('Invalid physical action')
    frames = data['frames']
    if frames[0, 0] != 0 or not np.array_equal(frames[:, 1]-frames[:, 0], np.ones(n)) or not np.array_equal(frames[1:, 0], frames[:-1, 1]):
        raise ValueError('Physical trajectory resets or gaps')
    if report['paper_health_summary']['validated_steps'] != n:
        raise ValueError('Not every transition passed the physics checks')
    if not np.array_equal(np.unique(data['goal_index']), np.arange(task['folds'])):
        raise ValueError('Missing fold operations')
    if np.any(np.diff(data['goal_index']) < 0) or np.any(np.diff(data['goal_index']) > 1):
        raise ValueError('Invalid operation order')
    predicted = command_actions(data['obs/control_targets'], data['next_obs/control_targets'],
                                meta['dt'], meta['action_scale'])
    action_error = float(abs(predicted-data['actions']).max())
    if action_error > 3e-5:
        raise ValueError(f'Action/command misalignment: {action_error}')
    control_gap = float(abs(data['next_obs/control_targets'][:-1]-data['obs/control_targets'][1:]).max())
    if control_gap > 1e-6:
        raise ValueError('Hand command discontinuity at an operation boundary')
    same_goal = data['goal_index'][1:] == data['goal_index'][:-1]
    for key in (k for k in data if k.startswith('obs/')):
        if not np.allclose(data['next_'+key][:-1][same_goal], data[key][1:][same_goal], atol=1e-6, rtol=0):
            raise ValueError('Pre/post state discontinuity: '+key)
    with np.load(meta['paper_mesh']) as mesh:
        sample_uv = mesh['sample_uv'].copy()
        rest, faces = mesh['positions'].copy(), mesh['triangles'].copy()
    with np.load(Path(task['directory'])/'targets.npz', allow_pickle=False) as reference:
        if not np.allclose(sample_uv, reference['sample_uv'], atol=1e-12, rtol=0):
            raise ValueError('Mesh and task material sample layouts differ')
    goals, segments = [], []
    registered_task = OrigamiTask(task['directory'], tolerance_m=meta['goal_tolerance_m'])
    for i in range(task['folds']):
        goal = FoldGoal(**json.loads((path.parent/('goal.json' if i == 0 else f'goal_{i}.json')).read_text()))
        goals.append(goal)
        rows = np.flatnonzero(data['goal_index'] == i)
        start, stop = int(rows[0]), int(rows[-1]+1)
        last = data['next_obs/paper'][stop-1].reshape(-1, 7)
        measure = goal.measure(last[:, :3] @ goal.basis.T+goal.origin, last[:, 3:6] @ goal.basis.T)
        first = data['obs/paper'][start].reshape(-1, 7)
        world_first = first[:, :3] @ goal.basis.T+goal.origin
        if i == 0:
            if not np.allclose(world_first, MaterialSampler(rest, faces, sample_uv).sample(rest), atol=1e-6, rtol=0):
                raise ValueError('Initial physical state is not the declared flat paper')
        else:
            previous = goals[i-1]
            old = data['next_obs/paper'][start-1].reshape(-1, 7)
            if not np.allclose(world_first, old[:, :3]@previous.basis.T+previous.origin, atol=1e-6, rtol=0):
                raise ValueError('Paper position reset at operation boundary')
            if not np.allclose(first[:, 3:6]@goal.basis.T, old[:, 3:6]@previous.basis.T, atol=1e-5, rtol=0) or not np.array_equal(first[:, 6], old[:, 6]):
                raise ValueError('Paper velocity/history reset at operation boundary')
        registered_goal=registered_task.goal(i, first[:, :3] @ goal.basis.T+goal.origin)
        if not np.allclose(registered_goal.target_positions, goal.target_positions, atol=2e-6, rtol=0):
            raise ValueError('Recorded target differs from the registered task geometry')
        initial_measure = goal.measure(first[:, :3] @ goal.basis.T+goal.origin, first[:, 3:6] @ goal.basis.T)
        relative_error = measure['moving_error_m']/max(initial_measure['moving_error_m'], 1e-6)
        if not measure['within_goal']:
            raise ValueError(f'Fold {i} has not achieved its physical target')
        if relative_error > .4:
            raise ValueError(f'Fold {i} retains {relative_error:.1%} of its initial target error; small-flap false positive')
        if not np.allclose(data['obs/goal'][rows], goal.encode(), atol=1e-6, rtol=0):
            raise ValueError('Recorded geometric goal differs from manifest')
        if i < task['folds']-1:
            evidence = report['operation_reports'][i]
            if evidence['frame'] != int(frames[stop-1, 1]) or not evidence['measure']['within_goal']:
                raise ValueError('Handoff evidence mismatches physical frame')
        segments.append(dict(operation=i, start=start, stop=stop, measure=measure,
            initial_measure=initial_measure, relative_target_error=relative_error,
            handoff=handoff_condition(i, task['folds']).tolist(),
            initial_paper_history_max_rad=float(abs(data['obs/paper'][start].reshape(-1, 7)[:, 6]).max())))
    # Independently require release of grip, fixture, and fading constraints.
    final = {k[9:]: v[-1] for k, v in data.items() if k.startswith('next_obs/')}
    if np.any(final['grasp_assist'][[0, 2]] != 0) or np.any(final['support_assist'].reshape(-1, 6)[:, 5] != 0) or np.any(final['constraint_release'].reshape(-1, 4)[:, 0] != 0):
        raise ValueError('Terminal auxiliary grasp/support not released')
    hold_steps = int(np.ceil(handoff_condition(task['folds']-1, task['folds'])[-1]/meta['dt']))
    if n < hold_steps or not np.all(data['goal_index'][-hold_steps:] == task['folds']-1):
        raise ValueError('Missing terminal stable hold')
    if (np.any(data['next_obs/grasp_assist'][-hold_steps:, [0, 2]] != 0)
            or np.any(data['next_obs/support_assist'][-hold_steps:].reshape(hold_steps, -1, 6)[:, :, 5] != 0)
            or np.any(data['next_obs/constraint_release'][-hold_steps:].reshape(hold_steps, -1, 4)[:, :, 0] != 0)):
        raise ValueError('Terminal one-second hold still contains active assistance bindings')
    for sample in data['next_obs/paper'][-hold_steps:].reshape(hold_steps, -1, 7):
        if not goals[-1].measure(sample[:, :3]@goals[-1].basis.T+goals[-1].origin,
                                 sample[:, 3:6]@goals[-1].basis.T)['within_goal']:
            raise ValueError('Terminal one-second shape/velocity hold failed')
    with np.load(path.parent/'paper_trajectory.npz', allow_pickle=False) as recording:
        actual_final = MaterialSampler(rest, faces, sample_uv).sample(recording['positions'][-1])
    observed_final = final['paper'].reshape(-1, 7)[:, :3]@goals[-1].basis.T+goals[-1].origin
    if not np.allclose(actual_final, observed_final, atol=1e-6, rtol=0):
        raise ValueError('Rendered physics and learning observations disagree')
    audit = dict(id=entry['id'], task=entry['task'], split=entry['split'], samples=n,
        action_reconstruction_max_error=action_error, boundary_control_max_error=control_gap,
        transition_sha256=digest(path/'transitions.npz'), segments=segments,
        transition_content_sha256=transition_content_digest(data),
        source_episode=str(path.resolve()), terminal_release=True,
        terminal_verified_hold_seconds=hold_steps*meta['dt'],
        common_contract=physics_contract(meta))
    return meta, data, goals, sample_uv, audit


def export_dataset(protocol_path, destination, *, require_all=True, selections=None):
    protocol = load_protocol(protocol_path)
    selections = {} if selections is None else json.loads(Path(selections).read_text())
    if set(selections)-{e['id'] for e in protocol['episodes']}:
        raise ValueError('Selection contains an unregistered task or episode')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    accepted, rejected = [], []
    contract, shapes = None, None
    with h5py.File(destination/'demonstrations.hdf5', 'x') as f:
        data_group, mask = f.create_group('data'), f.create_group('mask')
        split = dict(train=[], valid=[])
        fingerprints = set()
        total = 0
        for entry in protocol['episodes']:
            entry = dict(entry)
            if entry['id'] in selections:
                choice = selections[entry['id']]
                if set(choice) != {'source_episode', 'reason'} or not choice['reason']:
                    raise ValueError('Selection may only change the physical attempt, with an explanation')
                entry['source_episode'] = choice['source_episode']
            try:
                meta, arrays, goals, uv, audit = audit_episode(entry, protocol['tasks'][entry['task']])
                current = audit['common_contract']
                if contract is not None and current != contract:
                    raise ValueError('Different physics/action contracts')
                if audit['transition_content_sha256'] in fingerprints:
                    raise ValueError('Duplicate physical trajectory')
            except (OSError, ValueError, KeyError) as error:
                rejected.append(dict(id=entry['id'], reason=str(error)))
                continue
            contract = current
            fingerprints.add(audit['transition_content_sha256'])
            name = f'demo_{len(accepted)}'
            g = data_group.create_group(name)
            n = len(arrays['actions'])
            completion = np.zeros(n, np.float32)
            raw_keys = {k[4:] for k in arrays if k.startswith('obs/')}
            encoded_arrays = {}
            for segment, goal in zip(audit['segments'], goals):
                start, stop = segment['start'], segment['stop']
                completion[stop-1] = 1.
                for prefix in ('obs/', 'next_obs/'):
                    raw = {key: arrays[prefix+key][start:stop] for key in raw_keys}
                    extra = augment_observation(raw, goal, uv,
                        meta['grasp_assist']['scored_paper']['segments'], segment['handoff'])
                    for key, value in extra.items():
                        shape = value.shape[1:] if key in raw else value.shape
                        if prefix+key not in encoded_arrays:
                            encoded_arrays[prefix+key] = np.zeros((n, *shape), np.float32)
                        encoded_arrays[prefix+key][start:stop] = value
            arrays.update(encoded_arrays)
            episode_shapes = {k[4:]: list(v.shape[1:]) for k, v in arrays.items() if k.startswith('obs/')}
            if shapes is not None and shapes != episode_shapes:
                raise ValueError('Mixed observation schemas')
            shapes = episode_shapes
            arrays['operation_done'] = completion
            arrays['dones'] = np.arange(n) == n-1
            arrays['rewards'] = arrays['dones'].astype(np.float32)
            arrays['next_goal_index'] = np.r_[arrays['goal_index'][1:], arrays['goal_index'][-1]]
            for key, value in arrays.items():
                g.create_dataset(key, data=value, compression='gzip', shuffle=True)
            g.attrs.update(num_samples=n, source_episode=audit['source_episode'],
                episode_id=entry['id'], task=entry['task'], split=entry['split'],
                segments=json.dumps(audit['segments']), metadata=json.dumps(meta))
            split[entry['split']].append(name.encode())
            audit['dataset_group'] = name
            accepted.append(audit)
            total += n
        for key, values in split.items():
            mask.create_dataset(key, data=np.asarray(values, dtype='S'))
        data_group.attrs['total'] = total
        data_group.attrs['env_args'] = json.dumps(dict(env_name='FoldHandPaper', type=0, env_kwargs=contract))
        f.attrs.update(schema_version=SCHEMA_VERSION, protocol_sha256=digest(protocol_path),
            paper_semantics='81 material samples: xyz, velocity xyz, sin(crease history), cos(crease history)',
            completion_semantics='operation_done is a post-action verified handoff event, not elapsed time or a policy input',
            next_obs_semantics='post-action state encoded under the current goal; next_policy_obs is next row obs after goal switch')
    summary = dict(schema_version=SCHEMA_VERSION, protocol_sha256=digest(protocol_path),
        paper_history_encoding='sin_cos; original signed angles retained in immutable source episode recordings',
        selected_attempts=selections,
        accepted=accepted, rejected=rejected, total_transitions=total, observation_shapes=shapes,
        split_counts={k: len(v) for k, v in split.items()},
        heldout_combinations=protocol['heldout_combinations'], training_started=False,
        ready=not rejected and bool(split['train']) and bool(split['valid']))
    (destination/'manifest.json').write_text(json.dumps(summary, indent=2)+'\n')
    (destination/'segments.json').write_text(json.dumps([
        dict(episode_id=e['id'], dataset_group=e['dataset_group'], split=e['split'],
             task=e['task'], **segment) for e in accepted for segment in e['segments']], indent=2)+'\n')
    if require_all and not summary['ready']:
        raise ValueError('Collection incomplete or invalid; see manifest.json. Partial export is NOT ready.')
    return summary
