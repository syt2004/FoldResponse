"""Optional geometric clearance for an open, ungrasped hand above flat paper.

This is an explicit hybrid robot controller. It does not change paper states,
contacts, attachment IDs, or closing intent. Convex-hull clearance is deliberately
conservative and is disabled for nonplanar sheets and nearly vertical panels.
"""
import numpy as np
from scipy.spatial import ConvexHull


class OpenHandClearance:
    def __init__(self, vertices, scale, config, *, broad_phase=False):
        self.vertices = vertices
        self.scale = np.asarray(scale)
        self.config = dict(config)
        self.events = []
        self.active = set()
        self.corrected_steps = 0
        self.radii = None
        if broad_phase:
            self.radii = {s: np.array([np.linalg.norm(v, axis=1).max(initial=0.) for v in vv])
                          for s, vv in vertices.items()}
        if not 0 < config['clearance_m'] <= .015:
            raise ValueError('Invalid open-hand clearance')
        if not 0 < config['speed_m_s'] <= .04:
            raise ValueError('Invalid clearance correction speed')

    def apply(self, action, raw, holds, step, intended_command):
        result = np.array(action, dtype=float, copy=True)
        paper = np.asarray(raw['paper_positions'])
        center = paper.mean(0)
        _, _, vh = np.linalg.svd(paper-center, full_matrices=False)
        normal = vh[-1] * (1 if vh[-1, 1] >= 0 else -1)
        height = (paper-center) @ normal
        active = set()
        if np.ptp(height) <= .003 and normal[1] >= .7:
            basis = vh[:2].T
            equations = None
            for h, side in enumerate(('left', 'right')):
                start = h*38+16
                q = np.asarray(raw['joint_positions'])[h]
                intended = np.asarray(intended_command)[start:start+22]
                if holds[side] or max(np.max(abs(q)), np.max(abs(intended))) > np.deg2rad(15):
                    continue
                # A hand already below the sheet may legitimately approach its
                # underside. This above-sheet guard must never pull it through.
                poses = np.asarray(raw['hand_transforms'])[h]
                if (poses[0, :3, 3]-center) @ normal <= 0:
                    continue
                if self.radii is not None:
                    # A bounding sphere entirely above the threshold cannot
                    # activate clearance. Keep the original narrow test otherwise.
                    lower = ((poses[:,:3,3]-center) @ normal -
                             np.linalg.norm(normal @ poses[:,:3,:3],axis=1)*self.radii[side])
                    if lower.min()-height.max() > self.config['clearance_m']+.005001:
                        continue
                if equations is None:
                    equations = ConvexHull((paper-center) @ basis).equations
                lowest = np.inf
                for pose, points in zip(poses, self.vertices[side], strict=True):
                    if not len(points):
                        continue
                    world = points @ pose[:3, :3].T + pose[:3, 3]
                    projected = (world-center) @ basis
                    inside = np.all(projected @ equations[:, :2].T + equations[:, 2] <= .003, axis=1)
                    if inside.any():
                        lowest = min(lowest, float(((world[inside]-center) @ normal).min()-height.max()))
                if lowest >= self.config['clearance_m']+.005:
                    continue
                base = h*28
                velocity = result[base:base+3]*self.scale[base:base+3]
                required = min(self.config['speed_m_s'], max(0., 5*(self.config['clearance_m']-lowest)))
                if velocity @ normal < required:
                    velocity += (required-velocity @ normal)*normal
                    result[base:base+3] = velocity/self.scale[base:base+3]
                    # Avoid sweeping extended fingers into the paper while the
                    # measured mesh is already near its surface.
                    result[base+3:base+6] = 0.
                    active.add(side)
                    if side not in self.active:
                        self.events.append(dict(step=step, side=side, event='clearance_begin', clearance_m=lowest))
        for side in self.active-active:
            self.events.append(dict(step=step, side=side, event='clearance_end'))
        self.active = active
        self.corrected_steps += bool(active)
        return result
