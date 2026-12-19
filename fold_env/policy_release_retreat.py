"""Optional wrist guard while a released pinch is still touching folded paper.

Only remove upward velocity while actual surface vertices remain underneath the
sheet. Learned tangential retreat, rotation and every finger command are kept.
No paper state, contact pair, attachment or joint target is assigned here.
"""
import numpy as np
from scipy.spatial import ConvexHull, QhullError


RELEASE_RETREAT_V1 = dict(version='released_contact_normal_guard_v1',
    max_sheet_extent_m=.02, minimum_normal_y=.7, below_sheet_m=.001,
    hull_margin_m=.003)


class ReleasedContactRetreat:
    def __init__(self, vertices, scale, config):
        if config != RELEASE_RETREAT_V1:
            raise ValueError('Unsupported released-contact retreat contract')
        self.vertices, self.scale, self.config = vertices, np.asarray(scale), dict(config)
        self.active = set()
        self.events = []
        self.corrected_steps = 0

    def apply(self, action, raw, captures, contacts, opening_hands, fold_stable,
              operation, step):
        result = np.asarray(action, dtype=float).copy()
        active = set()
        eligible = [h for h, side in enumerate(('left', 'right'))
                    if fold_stable and opening_hands[h] and
                    captures[side] == 0 and contacts[side] > 0]
        if eligible:
            paper = np.asarray(raw['paper_positions'])
            center = paper.mean(0)
            _, singular, vh = np.linalg.svd(paper-center, full_matrices=False)
            normal = vh[-1] * (1 if vh[-1, 1] >= 0 else -1)
            heights = (paper-center) @ normal
            if (singular[1] > 1e-8 and normal[1] >= self.config['minimum_normal_y']
                    and np.ptp(heights) <= self.config['max_sheet_extent_m']):
                basis = vh[:2].T
                try:
                    equations = ConvexHull((paper-center) @ basis).equations
                except QhullError:
                    equations = None
                if equations is not None:
                    for h in eligible:
                        side = ('left', 'right')[h]
                        poses = np.asarray(raw['hand_transforms'])[h]
                        # Do not redirect a hand approaching from underneath.
                        if (poses[0, :3, 3]-center) @ normal <= 0:
                            continue
                        base = h*28
                        velocity = result[base:base+3]*self.scale[base:base+3]
                        upward = float(velocity @ normal)
                        if upward <= 0:
                            continue
                        lowest = np.inf
                        for pose, points in zip(poses, self.vertices[side], strict=True):
                            if not len(points):
                                continue
                            world = points @ pose[:3, :3].T + pose[:3, 3]
                            projected = (world-center) @ basis
                            inside = np.all(projected @ equations[:, :2].T + equations[:, 2]
                                            <= self.config['hull_margin_m'], axis=1)
                            if inside.any():
                                lowest = min(lowest, float(((world[inside]-center) @ normal).min()
                                                           - heights.min()))
                        if lowest >= -self.config['below_sheet_m']:
                            continue
                        # Orthogonal projection cannot increase commanded speed.
                        result[base:base+3] = (velocity-upward*normal)/self.scale[base:base+3]
                        active.add(side)
                        if side not in self.active:
                            self.events.append(dict(step=step, operation=operation, side=side,
                                event='release_retreat_begin', below_sheet_m=lowest,
                                native_contacts=int(contacts[side]), removed_upward_m_s=upward))
        for side in self.active-active:
            self.events.append(dict(step=step, operation=operation, side=side,
                                    event='release_retreat_end'))
        self.active = active
        self.corrected_steps += bool(active)
        return result
