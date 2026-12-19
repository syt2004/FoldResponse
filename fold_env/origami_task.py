"""Material-identified multi-fold targets, placed using the actual previous state."""

import json
from pathlib import Path
import numpy as np
from fold_env.tasks import FoldGoal


class OrigamiTask:
    def __init__(self, directory, tolerance_m=.015, support_execution=False, small_panel_operations=()):
        if not np.isfinite(tolerance_m) or tolerance_m<=0:
            raise ValueError('Task tolerance must be positive and finite')
        self.tolerance_m=float(tolerance_m)
        self.support_execution=bool(support_execution)
        self.small_panel_operations=set(small_panel_operations)
        path = Path(directory)
        self.metadata = json.loads((path/'operations.json').read_text())
        with np.load(path/'targets.npz', allow_pickle=False) as archive:
            self.arrays = {k: archive[k].copy() for k in archive.files}
        self.sample_uv = self.arrays['sample_uv']

    def goal(self, index, actual_positions):
        """Only constructs a reference; never changes simulator state.

        Fit the unchanged material region to the real current paper pose. Apply
        that same transform to both the crease frame and next shape target.
        """
        before, after = self.arrays['states'][index:index+2]
        fixed = self.arrays['fixed'][index]
        moving = self.arrays['moving'][index]
        operation = self.metadata['operations'][index]
        kind = operation.get('operation', 'fold')
        actual_positions = np.asarray(actual_positions)
        if actual_positions.shape != before.shape or not np.isfinite(actual_positions).all():
            raise ValueError('Task target needs current positions at its material samples')
        anchor = np.ones(len(fixed), dtype=bool) if kind == 'flip' else fixed
        if anchor.sum() < 3:
            raise ValueError('Task pose requires at least three material anchor samples')
        center = before[anchor].mean(axis=0)
        actual_center = actual_positions[anchor].mean(axis=0)
        u, singular, vh = np.linalg.svd((before[anchor]-center).T @ (actual_positions[anchor]-actual_center))
        if singular[1] < 1e-12:
            raise ValueError('Task pose anchor samples are collinear')
        rotation = u @ np.diag([1.,1.,np.linalg.det(u @ vh)]) @ vh
        target = (after-center) @ rotation+actual_center
        origin = (self.arrays['origins'][index]-center) @ rotation+actual_center
        basis = rotation.T @ self.arrays['bases'][index]
        if self.support_execution and kind in ('fold','unfold'):
            # Tutorial coordinates may describe rotating most of a folded
            # object around a stationary corner. If that moving region spans
            # both sides of the axis, its half-turn crosses the support plane.
            # The complementary fold has exactly the same final material
            # shape, up to one proper rigid half-turn of the complete object.
            reference=(before-center)@rotation+actual_center
            axis=basis[:,2].copy()
            up=np.array([0.,1.,0.]);normal=up-axis*(up@axis)
            normal/=np.linalg.norm(normal)
            radial=(reference-origin)@np.cross(normal,axis)
            straddles=lambda mask: bool((radial[mask]>.002).any() and (radial[mask]<-.002).any())
            alternate=fixed & (np.abs(radial)>2e-5)
            prefer_small=(index in getattr(self,'small_panel_operations',())
                          and alternate.sum()<moving.sum())
            if (straddles(moving) or prefer_small) and alternate.sum()>=3 and not straddles(alternate):
                half_turn=2*np.outer(axis,axis)-np.eye(3)
                target=(target-origin)@half_turn.T+origin
                moving=alternate
                fixed=~moving
                if np.linalg.norm(target[fixed]-reference[fixed],axis=1).max()>5e-5:
                    raise ValueError('Complementary execution changed the stationary material shape')
            if np.cross(axis,(reference[moving]-origin).mean(axis=0))[1]<0:axis=-axis
            basis=np.stack([np.cross(normal,axis),normal,axis],axis=1)
        return FoldGoal(operation['name'], kind,
                        self.arrays['crease_uv'][index], moving, fixed,
                        self.arrays['face_ids'][index], target, origin, basis,
                        operation.get('angle_rad', np.pi),
                        tolerance_m=self.tolerance_m, pose_invariant=kind!='flip')
