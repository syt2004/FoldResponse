"""Optional practical handoff for stable, fully detached intermediate unfolds."""
import numpy as np

RELEASED_UNFOLD_V1 = dict(version='released_intermediate_unfold_v1',
                         goal_tolerance_m=.08, paper_speed_m_s=.02)
CAPTURED_UNFOLD_V1 = 'observed_intermediate_unfold_release_v1'


def intermediate_unfold_tolerance(profile, operation, final_operation):
    if profile not in (None, CAPTURED_UNFOLD_V1):
        raise ValueError('Unknown intermediate unfold release profile')
    if profile and operation == 'unfold' and not final_operation:
        return RELEASED_UNFOLD_V1['goal_tolerance_m']
    return None


def intermediate_unfold_release_ready(profile, operation, final_operation, measure, speed_limit):
    tolerance = intermediate_unfold_tolerance(profile, operation, final_operation)
    if tolerance is None:
        return False
    values = np.asarray([measure['moving_error_m'], measure['fixed_error_m'], measure['speed_ms']])
    return bool(np.isfinite(values).all() and (values >= 0).all() and
                max(values[:2]) < tolerance and values[2] < speed_limit)


def released_unfold_ready(config, operation, final_operation, grasp_seen,
                          captures, holds, support_clear, release_clear, measure):
    """Allow learned opening and a later open-palm handoff, never set actions.

    Four physical evaluations released a recognizable intermediate sheet at
    6.4--6.6 cm residual, then could not execute predicted palm opening because
    the captured-fold entry gate requires 5 cm. Final work acceptance is unchanged.
    """
    if config != RELEASED_UNFOLD_V1:
        raise ValueError('Unknown released-unfold contract')
    if (operation != 'unfold' or final_operation or not grasp_seen or
            not support_clear or not release_clear):
        return False
    if any(captures[side] != 0 or holds[side] != 0 for side in ('left','right')):
        return False
    if holds.get('pending_release',0) or holds.get('support_fixture',0):
        return False
    values=np.asarray([measure['moving_error_m'],measure['fixed_error_m'],measure['speed_ms']])
    return bool(np.isfinite(values).all() and (values>=0).all() and
                max(values[:2])<config['goal_tolerance_m'] and values[2]<config['paper_speed_m_s'])
