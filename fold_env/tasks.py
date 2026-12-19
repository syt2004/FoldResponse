"""Material-coordinate fold goals and fixed-size observations for imitation learning.

This module never moves simulation vertices. Targets are references only.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


class MaterialSampler:
    """Barycentric sampling on the original mesh, preserving material identity."""

    def __init__(self, rest, faces, uv):
        self.faces = np.asarray(faces, dtype=int)
        self.uv = np.asarray(uv, dtype=float)
        tri = np.asarray(rest)[self.faces][:, :, [0, 2]]
        inverse = np.linalg.inv(np.stack((tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=-1))
        weights = []
        indices = []
        for p in self.uv:
            w12 = np.einsum('tij,tj->ti', inverse, p-tri[:, 0])
            w = np.c_[1-w12.sum(axis=1), w12]
            valid = np.flatnonzero(w.min(axis=1) >= -1e-8)
            if not len(valid):
                raise ValueError(f'Material sample outside paper: {p}')
            i = valid[0]
            indices.append(self.faces[i])
            weights.append(w[i])
        self.indices, self.weights = np.array(indices), np.array(weights)

    def sample(self, vertex_values):
        return np.einsum('ni,ni...->n...', self.weights, np.asarray(vertex_values)[self.indices])


@dataclass
class FoldGoal:
    name: str
    operation: str
    crease_uv: np.ndarray
    moving: np.ndarray
    fixed: np.ndarray
    layer_ids: np.ndarray
    target_positions: np.ndarray
    origin: np.ndarray
    basis: np.ndarray
    angle_rad: float
    tolerance_m: float = 0.015
    stable_speed_ms: float = 0.025
    translation_invariant: bool = True
    pose_invariant: bool = True

    def __post_init__(self):
        for key in ('crease_uv', 'moving', 'fixed', 'layer_ids', 'target_positions', 'origin', 'basis'):
            setattr(self, key, np.asarray(getattr(self, key)))
        n = len(self.moving)
        if self.operation not in ('fold', 'unfold', 'flip'):
            raise ValueError('Unsupported operation')
        if self.target_positions.shape != (n, 3) or self.fixed.shape != (n,) or self.layer_ids.shape != (n,):
            raise ValueError('Goal must use the fixed material sample layout')
        if not self.moving.any() or np.any(self.moving.astype(bool) & self.fixed.astype(bool)):
            raise ValueError('Moving and fixed regions must be nonempty/disjoint')
        if self.crease_uv.shape != (2, 2) or self.basis.shape != (3, 3) or self.origin.shape != (3,):
            raise ValueError('Invalid crease frame')
        if not np.allclose(self.basis.T @ self.basis, np.eye(3), atol=1e-6) or np.linalg.det(self.basis) < 0.99:
            raise ValueError('Crease frame must be a right-handed rotation')
        if not all(np.isfinite(getattr(self, k)).all() for k in ('target_positions', 'crease_uv', 'basis', 'origin', 'layer_ids')):
            raise ValueError('Nonfinite goal')
        if not np.isfinite(self.angle_rad) or min(self.tolerance_m, self.stable_speed_ms) <= 0:
            raise ValueError('Invalid goal limits')

    def encode(self):
        kind = np.eye(3)[('fold', 'unfold', 'flip').index(self.operation)]
        target = (self.target_positions-self.origin) @ self.basis
        return np.r_[kind, self.angle_rad, self.crease_uv.ravel(), self.moving,
                     self.fixed, self.layer_ids, target.ravel()].astype(np.float32)

    def measure(self, positions, velocity):
        moving = self.moving.astype(bool)
        fixed = self.fixed.astype(bool)
        # Supported paper can translate/rotate on the support. Fit a proper rigid
        # transform on the fixed MATERIAL panel, never fit the moving panel to
        # its target. Flip operations must still meet their orientation target.
        anchor = fixed if fixed.any() else np.ones(len(positions), dtype=bool)
        shift = (positions[anchor]-self.target_positions[anchor]).mean(axis=0) if self.translation_invariant else np.zeros(3)
        aligned = self.target_positions+shift
        rotation_angle = 0.0
        if self.pose_invariant and self.operation in ('fold','unfold') and fixed.sum() >= 3:
            tmean = self.target_positions[fixed].mean(axis=0)
            pmean = positions[fixed].mean(axis=0)
            u, _, vh = np.linalg.svd((self.target_positions[fixed]-tmean).T @ (positions[fixed]-pmean))
            correction = np.diag([1.,1.,np.linalg.det(u @ vh)])
            rotation = u @ correction @ vh
            aligned = (self.target_positions-tmean) @ rotation+pmean
            rotation_angle = float(Rotation.from_matrix(rotation.T).magnitude())
        error = np.linalg.norm(positions-aligned, axis=1)
        moving_error = float(np.quantile(error[moving], .9))
        fixed_error = float(np.quantile(error[fixed], .9)) if fixed.any() else 0.0
        speed = float(np.quantile(np.linalg.norm(velocity, axis=1), .9))
        return dict(moving_error_m=moving_error, fixed_error_m=fixed_error,
                    translation_drift_m=float(np.linalg.norm(shift)),
                    rigid_rotation_rad=rotation_angle,
                    speed_ms=speed, within_goal=(max(moving_error, fixed_error) < self.tolerance_m
                                               and speed < self.stable_speed_ms))


def single_fold_goal(rest, faces, sampler, positions, crease_uv, angle_rad, moving_sign=1):
    """Reference rotation about a material crease in the current physical state.

    This constructor covers a straight crease; layered/selected-face goals must
    provide an explicit moving mask through FoldGoal rather than infer by side.
    """
    crease_uv = np.asarray(crease_uv, dtype=float)
    anchor = MaterialSampler(rest, faces, crease_uv).sample(positions)
    axis = anchor[1]-anchor[0]
    axis /= np.linalg.norm(axis)
    normal = np.array([0., 1., 0.])
    normal -= axis * (normal @ axis)
    if np.linalg.norm(normal) < 1e-6:
        raise ValueError('Specify an explicit crease frame for a vertical crease')
    normal /= np.linalg.norm(normal)
    basis = np.stack((np.cross(normal, axis), normal, axis), axis=1)
    d, p = crease_uv[1]-crease_uv[0], sampler.uv-crease_uv[0]
    signed = (d[0]*p[:, 1]-d[1]*p[:, 0])*moving_sign
    moving, fixed = signed > 1e-8, signed < -1e-8
    target = sampler.sample(positions).copy()
    rotation = Rotation.from_rotvec(axis*angle_rad).as_matrix()
    target[moving] = (target[moving]-anchor[0]) @ rotation.T+anchor[0]
    return FoldGoal('single_fold', 'fold', crease_uv, moving, fixed, np.zeros(len(target)),
                    target, anchor[0], basis, angle_rad)


class GoalObservation:
    def __init__(self, sampler):
        self.sampler = sampler

    def encode(self, raw, goal, crease_features):
        """Crease history must be supplied explicitly, never silently zero-filled."""
        p = self.sampler.sample(raw['paper_positions'])
        v = self.sampler.sample(raw['paper_velocity'])
        crease_features = np.asarray(crease_features)
        if crease_features.shape != (len(p),):
            raise ValueError('One crease-history feature required per material sample')
        hand = np.array(raw['hand_transforms'], copy=True)
        hand[..., :3, 3] = (hand[..., :3, 3]-goal.origin) @ goal.basis
        hand[..., :3, :3] = np.einsum('ij,...jk->...ik', goal.basis.T, hand[..., :3, :3])
        obs = dict(paper=np.c_[(p-goal.origin) @ goal.basis, v @ goal.basis, crease_features].ravel(),
                   hands=np.r_[hand.ravel(), raw['joint_positions'].ravel(), raw['joint_velocity'].ravel()],
                   control_targets=raw['targets'], goal=goal.encode())
        if 'grasp_assist' in raw:
            obs['grasp_assist'] = raw['grasp_assist']
        if 'support_assist' in raw:
            obs['support_assist'] = raw['support_assist']
        if 'constraint_release_weights' in raw:
            weights = raw['constraint_release_weights']
            sampled_weight = self.sampler.sample(weights[:, None])
            weighted_target = self.sampler.sample(raw['constraint_release_targets']*weights[:, None])
            local_target = (weighted_target-sampled_weight*goal.origin) @ goal.basis
            obs['constraint_release'] = np.c_[sampled_weight, local_target].ravel()
        if not all(np.isfinite(x).all() for x in obs.values()):
            raise ValueError('Nonfinite learning observation')
        return {k: np.asarray(v, dtype=np.float32) for k, v in obs.items()}


class GoalScheduler:
    def __init__(self, goals, stable_steps=5, timeout_steps=10000):
        if not goals or stable_steps < 1 or timeout_steps < stable_steps:
            raise ValueError('Invalid scheduler limits')
        self.goals = goals
        self.stable_steps, self.timeout_steps = stable_steps, timeout_steps
        self.index = self.hold = self.elapsed = 0

    def update(self, sampled_positions, sampled_velocity, *, can_transition=True):
        if self.index == len(self.goals):
            return dict(completed=True, timed_out=False)
        info = self.goals[self.index].measure(sampled_positions, sampled_velocity)
        self.elapsed += 1
        self.hold = self.hold+1 if info['within_goal'] and can_transition else 0
        transitioned = self.hold >= self.stable_steps
        if transitioned:
            self.index += 1
            self.hold = self.elapsed = 0
        return dict(info, transitioned=transitioned, completed=self.index == len(self.goals),
                    timed_out=self.elapsed >= self.timeout_steps)
