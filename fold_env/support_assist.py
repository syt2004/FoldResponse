"""Goal-conditioned fixture for the unchanged material region.

Targets are captured from current positions, never from the folded target.
The fixture is active only while a hand touches or grasps the paper. It makes
the manipulation an explicitly fixture-assisted task, not free-paper folding.
"""
import copy
import numpy as np

SUPPORT_CONFIG = dict(version='fixed_material_fixture_v4', max_vertices=12,
                      material_margin_m=.015, grip_clearance_m=.035,
                      points_per_material_face=3, yield_to_fixed_region_grasp=True,
                      preserve_common_anchors_on_goal_change=True)


class SupportAssist:
    def __init__(self, rest, max_vertices=12):
        if max_vertices < 12 or max_vertices > 192 or max_vertices % 3:
            raise ValueError('Fixture capacity must be a multiple of three in [12,192]')
        self.config = dict(SUPPORT_CONFIG)
        if max_vertices != 12:
            self.config.update(version='fixed_material_fixture_v5_capacity', max_vertices=max_vertices)
        self.rest = np.asarray(rest)
        self.restore(None)

    def restore(self, state):
        self.state = copy.deepcopy(state) if state is not None else dict(eligible=[], groups=[], ids=[], targets=[])

    def snapshot(self):
        return copy.deepcopy(self.state)

    def configure(self, goal, sample_uv, *, fixed_vertex_mask=None):
        if fixed_vertex_mask is not None:
            fixed_vertex_mask=np.asarray(fixed_vertex_mask)
            if fixed_vertex_mask.dtype!=np.bool_ or fixed_vertex_mask.shape!=(len(self.rest),):
                raise ValueError('Exact fixed-material selection requires one boolean per paper vertex')
            self.config['fixed_vertex_selection']='reference_fixed_material_filter_v1'
        else:
            self.config.pop('fixed_vertex_selection',None)
        # Conservative material classification away from the boundary. No
        # world-coordinate or folded-target geometry enters this selection.
        if not np.asarray(goal.fixed, bool).any():
            # A whole-paper flip has no world-fixed material. Retaining old
            # fixture anchors would oppose the hands and falsify the operation.
            self.state = dict(eligible=[], groups=[], ids=[], targets=[])
            return
        distance = np.linalg.norm(self.rest[:, None, [0, 2]]-np.asarray(sample_uv)[None], axis=2)
        fixed = distance[:, np.asarray(goal.fixed, bool)].min(axis=1)
        moving = distance[:, np.asarray(goal.moving, bool)].min(axis=1)
        eligible = np.flatnonzero(moving-fixed > self.config['material_margin_m']).tolist()
        if fixed_vertex_mask is not None:
            # Only remove incorrectly classified candidates. Targets remain
            # observed paper positions, never reference geometry.
            eligible=[i for i in eligible if fixed_vertex_mask[i]]
        layers = np.asarray(goal.layer_ids)[distance.argmin(axis=1)]
        groups = [[i for i in eligible if layers[i] == layer] for layer in np.unique(layers[eligible])]
        if len(groups)*3 > self.config['max_vertices']:
            raise ValueError('Fixed material faces exceed the configured fixture capacity')
        if eligible != self.state['eligible'] or groups != self.state.get('groups'):
            retained = [(i, target) for i, target in zip(self.state['ids'], self.state['targets'])
                        if i in eligible]
            self.state = dict(eligible=eligible, groups=groups,
                              ids=[i for i, _ in retained], targets=[p for _, p in retained])

    def features(self):
        data = np.zeros((self.config['max_vertices'], 6))
        for i, (vertex, target) in enumerate(zip(self.state['ids'], self.state['targets'])):
            data[i] = np.r_[self.rest[vertex, [0, 2]], target, 1.]
        return data.ravel()

    def update(self, paper, touching, grasp_mask):
        mask, aim = np.zeros(len(paper), np.int32), paper.copy()
        if not self.state['eligible']:
            self.state.update(ids=[], targets=[])
            return mask, aim
        # A hand holding the fixed panel may intentionally lift or reposition
        # it. Do not oppose that action with a world-fixed fixture. When the
        # hand releases, capture the panel's then-current position instead.
        fixed_is_held = bool(np.asarray(grasp_mask)[self.state['eligible']].any())
        if not touching or fixed_is_held:
            self.state.update(ids=[], targets=[])
            return mask, aim
        if self.state['groups']:
            previous = dict(zip(self.state['ids'], self.state['targets']))
            selected = []
            # Support each fixed material face, including upper layers. Three
            # points on only the lowest face let earlier folds peel open.
            for group in self.state['groups']:
                candidates = np.asarray(group, dtype=int)
                if grasp_mask.any() and len(candidates):
                    distance = np.linalg.norm(paper[candidates, None]-paper[grasp_mask.astype(bool)][None], axis=2).min(axis=1)
                    candidates = candidates[distance > self.config['grip_clearance_m']]
                held = [i for i in group if i in previous]
                while len(held) < 3:
                    remaining = np.asarray([i for i in candidates if i not in held], dtype=int)
                    if not len(remaining):
                        break
                    q = paper[remaining]
                    if not held:
                        score = np.linalg.norm(q-q.mean(axis=0), axis=1)
                    elif len(held) == 1:
                        score = np.linalg.norm(q-paper[held[0]], axis=1)
                    else:
                        score = np.linalg.norm(np.cross(q-paper[held[0]], paper[held[1]]-paper[held[0]]), axis=1)
                        if score.max() < 1e-6:
                            break
                    held.append(int(remaining[score.argmax()]))
                selected.extend(held)
            if not selected:
                return mask, aim
            ids = np.asarray(selected, dtype=int)
            self.state.update(ids=ids.tolist(), targets=[previous.get(int(i), paper[i].tolist()) for i in ids])
        ids = np.asarray(self.state['ids'], dtype=int)
        # If a policy grasps a fixture vertex, release that fixture point;
        # never ask one material vertex to follow two targets.
        keep = ~grasp_mask[ids].astype(bool)
        ids = ids[keep]
        targets = np.asarray(self.state['targets']).reshape(-1,3)[keep]
        self.state.update(ids=ids.tolist(), targets=targets.tolist())
        mask[ids] = 1
        aim[ids] = targets
        return mask, aim
