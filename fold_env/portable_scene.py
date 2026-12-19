"""Construct the assisted demo directly at its flat-sheet initial condition."""
import copy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from fold_env.kinematic_demo import MODE
from fold_env.response_scene import fast_environment, hands
from fold_env.scored_paper import score_profile


def flat_scene(meta, args, config, variation, horizon):
    if config.get('simulation_mode') != MODE:
        raise ValueError('The portable scene only supports the assisted demo')
    with np.load(Path(args['paper_mesh']), allow_pickle=False) as mesh:
        rest, faces = mesh['positions'], mesh['triangles'].astype(np.int32)
    meta = copy.deepcopy(meta)
    meta['grasp_assist']['scored_paper'] = score_profile(args['paper_score_pattern'])
    offset = np.array([variation['x'], 0., variation['z']])
    if np.max(abs(offset)) > .03 or abs(variation['yaw']) > 15:
        raise ValueError('Initial hand perturbation outside the evaluation limits')
    yaw = Rotation.from_euler('y', variation['yaw'], degrees=True).as_matrix()
    targets = []
    for side, sign in [('left', 1), ('right', -1)]:
        base = np.eye(4)
        base[:3, :3] = yaw @ np.array([[0, 0, sign], [-1, 0, 0], [0, -sign, 0]])
        base[:3, 3] = [-sign * .325, .04, 0] + offset
        hand = hands()[side]
        wrist = base @ hand.rest[hand.meta['root_body']]
        wrist[:3, :3] = Rotation.from_matrix(wrist[:3, :3]).as_matrix()
        targets.append(np.r_[wrist.flatten(), np.zeros(22)])
    env = fast_environment(meta, rest, faces, rest, targets, config)
    env.horizon = horizon
    env.capture_drag_transition = None
    env.grip_release_strength = None
    env.paper_drag_events = []
    env.args.hand_paper_friction = args.get('hand_paper_friction')
    return env
