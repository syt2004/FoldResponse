"""Execute an existing learned plan past an ambiguous stationary pinch dwell."""
import numpy as np

FLIP_CHUNK_EXECUTION_V1 = dict(version='captured_rigid_flip_v1')
BIMANUAL_FOLD_CHUNK_EXECUTION_V1 = dict(version='captured_bimanual_crease_v1')
HELD_GOAL_REPLANNING_V1 = dict(version='observed_goal_entry_v1')
FLIP_RELEASE_EXECUTION_V1='observed_stable_rigid_flip_v1'
RELEASE_CONTINUATION_V1 = dict(version='observed_release_motion_v1',
                               goal_tolerance_m=.05, paper_speed_m_s=.10)
RELEASE_TURN_GUARD_V1 = dict(version='observed_remaining_fold_turn_v1',
                           maximum_remaining_turn_fraction=.50,
                           maximum_angle_degrees=90.)


def release_turn_ready(goal, positions, config):
    """A small positional error alone cannot finish a small, unturned flap.

    Measure moving-panel orientation after aligning the fixed material panel.
    This selects how much of the model's existing plan may execute; it does not
    generate wrist motion, open fingers, or alter the paper. Unfold/flip retain
    their existing gates.
    """
    if config != RELEASE_TURN_GUARD_V1:
        raise ValueError('Unknown release turn guard')
    if goal.operation != 'fold':
        return True
    from scipy.spatial.transform import Rotation
    positions = np.asarray(positions)
    target = np.asarray(goal.target_positions)
    moving, fixed = np.asarray(goal.moving, bool), np.asarray(goal.fixed, bool)
    turn = abs(float(goal.angle_rad))
    if (min(moving.sum(), fixed.sum()) < 3 or not np.isfinite(positions).all()
            or not np.isfinite(turn) or not 0 < turn <= np.pi):
        return False

    def fit(a, b, mask):
        am, bm = a[mask].mean(0), b[mask].mean(0)
        u, singular, v = np.linalg.svd((a[mask]-am).T @ (b[mask]-bm))
        if singular[1] < 1e-12:
            return None, None
        rotation = u @ np.diag([1., 1., np.linalg.det(u @ v)]) @ v
        return (a-am) @ rotation+bm, rotation

    aligned, _ = fit(target, positions, fixed)
    if aligned is None:
        return False
    _, rotation = fit(aligned, positions, moving)
    if rotation is None:
        return False
    remaining = Rotation.from_matrix(rotation.T).magnitude()
    return bool(remaining <= min(turn*config['maximum_remaining_turn_fraction'],
                                 np.deg2rad(config['maximum_angle_degrees'])))


def release_continuation_allowed(operation, measure, config, flip_release=None):
    """Bound motion during an already selected learned opening sequence.

    This never authorizes entering release: the original stable entry gate and
    predicted finger opening are still required. Goal changes reset the actor.
    """
    if config != RELEASE_CONTINUATION_V1:
        raise ValueError('Unknown release continuation contract')
    if flip_release not in (None,FLIP_RELEASE_EXECUTION_V1):
        raise ValueError('Unknown flip release execution')
    if not release_operation_eligible(operation,flip_release):
        return False
    values = np.asarray([measure['moving_error_m'], measure['fixed_error_m'],
                         measure['speed_ms']])
    return bool(np.isfinite(values).all() and (values >= 0).all() and
                max(values[:2]) < config['goal_tolerance_m'] and
                values[2] < config['paper_speed_m_s'])


def release_operation_eligible(operation,flip_release=None):
    if flip_release not in (None,FLIP_RELEASE_EXECUTION_V1):
        raise ValueError('Unknown flip release execution')
    return operation in ('fold','unfold') or (operation=='flip' and flip_release==FLIP_RELEASE_EXECUTION_V1)


def held_goal_replan(operation, measure, goal_tolerance_m):
    """Request fresh learned commands near the goal, without authorizing release.

    Long captured motion can reach the goal before its predicted endpoint.
    Speed/stability still gate release execution independently in the caller.
    """
    if operation not in ('fold', 'unfold'):
        return False
    errors = [measure['moving_error_m'], measure['fixed_error_m']]
    if (not np.isfinite(errors).all() or min(errors) < 0 or
            not np.isfinite(goal_tolerance_m) or not 0 < goal_tolerance_m <= .06):
        raise ValueError('Expected finite geometric errors and the existing release tolerance')
    return max(errors) < goal_tolerance_m


def held_execution_context(captures, panel, operation, *, flip_enabled=False,
                           bimanual_fold_enabled=False):
    both = captures['left'] > 0 and captures['right'] > 0
    flip = flip_enabled and operation == 'flip' and both
    crease = panel.get('constraint_frame') == 'observed_crease_hinge_v1'
    bimanual_fold = (bimanual_fold_enabled and operation in ('fold', 'unfold')
                    and both and crease and panel.get('single_side') is None)
    return dict(held_bimanual=bool(flip or bimanual_fold),
                held_fold=bool(flip or bimanual_fold or
                              (captures['right'] > 0 and captures['left'] == 0 and crease)))


def aligned_release_execution(saved, requested):
    """Allow the declared eligibility alignment, without altering learned intent."""
    if requested is None:
        return saved
    if requested == saved:
        return dict(requested)
    if isinstance(requested, dict) and 'turn_guard' in requested:
        if requested['turn_guard'] != RELEASE_TURN_GUARD_V1:
            raise ValueError('Unknown release turn guard')
        base = dict(requested)
        base.pop('turn_guard')
        aligned_release_execution(saved, base)
        return dict(requested)
    if isinstance(requested, dict) and 'continuation_guard' in requested:
        if requested['continuation_guard'] != RELEASE_CONTINUATION_V1:
            raise ValueError('Unknown release continuation contract')
        base = dict(requested)
        base.pop('continuation_guard')
        aligned_release_execution(saved, base)
        return dict(requested)
    if (isinstance(saved, dict) and saved.get('goal_tolerance_m') == .05
            and requested == dict(saved, goal_tolerance_m=.06)):
        return dict(requested)
    raise ValueError('Only5cm->6cm release eligibility alignment is supported')


def held_execution_limit(commands, base_steps, config, held_fold, both_hands=False):
    """No new commands: stop the longer chunk before predicted finger changes.

    Actual attachment and an active observed crease/rigid-carry constraint are
    prerequisites supplied by physics. For two-hand carry, check both hands.
    The caller invalidates the chunk when capture is lost or release is ready.
    """
    limit = config['max_execute_steps']
    tolerance = config['maximum_joint_change_degrees']
    if (type(limit) is not int or not base_steps <= limit <= len(commands)
            or not 0 < tolerance <= 15):
        raise ValueError('Invalid held learned-chunk execution contract')
    if not held_fold:
        return base_steps
    commands = np.asarray(commands)
    if commands.shape != (len(commands), 76) or not np.isfinite(commands).all():
        raise ValueError('Expected finite learned dual-hand command sequence')
    release_steps=config.get('predicted_release_steps')
    if release_steps is not None:
        if type(release_steps) is not int or not limit < release_steps <= len(commands):
            raise ValueError('Predicted release must fit within the learned horizon')
        selected=np.r_[16:38,54:76] if both_hands else np.r_[54:76]
        start=np.abs(commands[0,selected]).reshape(-1,22).max(axis=1)
        finish=np.abs(commands[release_steps-1,selected]).reshape(-1,22).max(axis=1)
        if np.all(start>np.deg2rad(45)) and np.all(finish<=np.deg2rad(5)):
            # Follow the existing motion-and-release forecast instead of
            # repeatedly discarding its opening tail. Capture loss and goal
            # changes still invalidate this plan in the actor.
            return release_steps
    joints = commands[:limit, np.r_[16:38,54:76]] if both_hands else commands[:limit, 54:76]
    changed = np.flatnonzero(np.max(np.abs(joints - joints[0]), axis=1) > np.deg2rad(tolerance))
    return max(base_steps, int(changed[0]) if len(changed) else limit)


def free_execution_limit(commands, base_steps, config, free_open):
    """Allow a learned open-hand route past a blocked short prefix.

    Stop before predicted pinching. Physical contact, attachment, or observed
    finger closing must invalidate this route at the next policy tick.
    """
    limit = config['max_execute_steps']
    tolerance = config['open_palm_degrees']
    if (type(limit) is not int or not base_steps <= limit <= len(commands)
            or not 0 < tolerance <= 5):
        raise ValueError('Invalid free learned-chunk execution contract')
    if not free_open:
        return base_steps
    commands = np.asarray(commands)
    if commands.shape != (len(commands), 76) or not np.isfinite(commands).all():
        raise ValueError('Expected finite learned dual-hand command sequence')
    joints = commands[:limit, np.r_[16:38, 54:76]]
    closing = np.flatnonzero(np.max(np.abs(joints), axis=1) > np.deg2rad(tolerance))
    return max(base_steps, int(closing[0]) if len(closing) else limit)
