"""Fast, explicitly assisted policy demo; not a contact-dynamics simulation.

The policy still observes the current state and commands the real hand DOFs.
Hand poses follow bounded commands by FK. Acquired geometric pinches activate
the existing wrist-driven flip/crease assistance; a first-order paper response
replaces FEM and full collision solving. No robot demonstration is replayed.
"""
import time
import numpy as np
from scipy.spatial.transform import Rotation
from fold_env.interactive import HandPaperEnv

MODE = 'kinematic_assisted_demo_v1'


class DemoClock:
    def __init__(self, frame):
        self.value = frame

    def frame(self):
        return self.value

    def dump(self):
        raise RuntimeError('Kinematic demo states cannot be saved as native physics checkpoints')


class KinematicDemoEnv(HandPaperEnv):
    def observe(self):
        return {key: value.copy() for key, value in self.last_obs.items()}

    def step(self, action):
        start = time.perf_counter()
        action = np.asarray(action, dtype=float)
        if action.shape != (56,) or not np.isfinite(action).all():
            raise ValueError('Invalid policy action')
        dt = self.args.dt
        old = self.last_obs
        targets, transforms, joints = {}, [], []
        frame = self.world.frame()
        for hi, (side, _, _, _, lower, upper, *_rest) in enumerate(self.hands):
            command = (np.clip(action, -1., 1.)*self.action_scale)[hi*28:(hi+1)*28]
            wrist, q = self.history[frame][side]
            wrist = wrist.copy()
            wrist[:3, 3] += command[:3]*dt
            if self.workspace_bounds is not None:
                wrist[:3, 3] = np.clip(wrist[:3, 3], *self.workspace_bounds)
            wrist[:3, :3] = Rotation.from_rotvec(command[3:6]*dt).as_matrix()@wrist[:3, :3]
            q = np.clip(q+command[6:]*dt, lower, upper)
            poses = self.grasp_assist.kinematics[side].fk(q, wrist)
            radii = getattr(self, '_floor_radii', None)
            if self.hand_floor_vertices is not None and (radii is None or
                    self._floor_possible(poses, radii[side])):
                # A geometric floor projection, not a force/contact solve.
                from fold_env.scene_layout import HAND_FLOOR_HEIGHT_M
                lowest = min(float((v@pose[:3,:3].T+pose[:3,3])[:,1].min())
                             for v,pose in zip(self.hand_floor_vertices[side],poses) if len(v))
                lift = max(0., HAND_FLOOR_HEIGHT_M+.002-lowest)
                if lift:
                    wrist[1,3] += lift
                    poses[:,1,3] += lift
            targets[side] = wrist, q
            transforms.append(poses)
            joints.append(q)
        transforms, joints = np.asarray(transforms), np.asarray(joints)
        previous = old['paper_positions']
        self.grasp_assist.current_frame = frame+1
        mask, aim = self.grasp_assist.update(previous, transforms, targets,
                                            commanded_hands=transforms)
        if self.support_assist is not None:
            fixed, fixed_aim = self.support_assist.update(previous, bool(mask.any()), mask)
            aim[fixed.astype(bool)] = fixed_aim[fixed.astype(bool)]
            mask |= fixed
        weights = mask.astype(float)
        if self.constraint_release is not None:
            mask, aim, weights = self.constraint_release.update(mask, aim)
        alpha = (1.-np.exp(-dt/.025))*weights
        paper = previous + alpha[:,None]*(aim-previous)
        paper[:,1] = np.maximum(paper[:,1], self.c['support_height']+5e-5)
        self.history[frame+1] = targets
        self.world.value += 1
        self.steps += 1
        self.previous_paper = previous.copy()
        raw = dict(paper_positions=paper, paper_velocity=(paper-previous)/dt,
                   hand_transforms=transforms, joint_positions=joints,
                   joint_velocity=(joints-old['joint_positions'])/dt,
                   targets=np.concatenate([x for side in targets
                                           for x in (targets[side][0].ravel(),targets[side][1])]),
                   grasp_assist=self.grasp_assist.features())
        if self.support_assist is not None:
            raw['support_assist'] = self.support_assist.features()
        if self.constraint_release is not None:
            raw['constraint_release_weights'] = self.constraint_release.weights.copy()
            raw['constraint_release_targets'] = self.constraint_release.targets.copy()
        if not all(np.isfinite(value).all() for value in raw.values()):
            raise RuntimeError('Nonfinite simplified state')
        self.last_obs = raw
        self.last_hand_contacts = dict(left=0,right=0)
        for observer in self.observers:
            observer(raw)
        self.history = {key:value for key,value in self.history.items() if key>=frame-1}
        self.done = self.steps >= self.horizon
        return raw, 0., False, self.done, dict(
            simulation_mode=MODE, success_evaluated=False,
            wall_seconds=time.perf_counter()-start,
            solver=dict(backend=MODE, completed=True, converged=None,
                        newton_iterations=0, last_line_search_alpha=None),
            hand_affine_strain=0., hand_surface_affine_strain=0., hand_proxy_affine_strain=0.)

    @staticmethod
    def _floor_possible(poses, radii):
        from fold_env.scene_layout import HAND_FLOOR_HEIGHT_M
        lower = poses[:,1,3] - np.linalg.norm(poses[:,1,:3], axis=1)*radii
        return lower.min() <= HAND_FLOOR_HEIGHT_M + .002001

    def enable_broad_phase(self):
        for kinematics in self.grasp_assist.kinematics.values():
            kinematics._batch_joint_rotations = True
        if self.hand_floor_vertices is not None:
            self._floor_radii = {
                s: np.array([np.linalg.norm(v, axis=1).max(initial=0.) for v in vertices])
                for s, vertices in self.hand_floor_vertices.items()}


def enable_kinematic_demo(env,dt=.005):
    if env.grasp_assist is None:
        raise ValueError('Kinematic demo requires explicitly declared grasp assistance')
    if not np.isfinite(dt) or not .005<=dt<=.02:
        raise ValueError('Demo integration clock must be 5..20ms')
    env.args.dt=float(dt)
    if env.constraint_release is not None:
        env.constraint_release.decrement=dt/env.constraint_release.config['seconds']
    env.native_world_for_initialization = env.world
    env.world = DemoClock(env.world.frame())
    env.__class__ = KinematicDemoEnv
    env.simulation_mode = MODE
    return dict(version=MODE, dt=dt, hand_motion='bounded_policy_commands_forward_kinematics',
                paper_motion='geometric_pinch_and_wrist_driven_goal_crease_assistance',
                paper_response_seconds=.025, full_contact_dynamics=False,
                normal_hand_paper_collision_solve=False, floor='geometric_projection',
                scope='Simplified closed-loop policy demo; not full-physics validation or new training data')
