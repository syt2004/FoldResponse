"""Fade previously active soft constraints after release, without moving targets."""
import numpy as np


class ConstraintRelease:
    def __init__(self, vertices, seconds, dt):
        if not np.isfinite(seconds) or seconds <= 0 or dt <= 0:
            raise ValueError('Constraint release needs positive duration and timestep')
        self.config = dict(version='linear_stiffness_decay_v1', seconds=float(seconds))
        self.vertices, self.decrement = vertices, dt/seconds
        self.restore(None)

    def restore(self, state):
        self.weights = np.zeros(self.vertices) if state is None else np.asarray(state['weights']).copy()
        self.targets = np.zeros((self.vertices, 3)) if state is None else np.asarray(state['targets']).copy()
        if (self.weights.shape != (self.vertices,) or self.targets.shape != (self.vertices, 3)
                or not np.isfinite(self.weights).all() or not np.isfinite(self.targets).all()
                or (self.weights < 0).any() or (self.weights > 1).any()):
            raise ValueError('Invalid constraint-release state')

    def snapshot(self):
        return dict(weights=self.weights.tolist(), targets=self.targets.tolist())

    def update(self, active, targets):
        active = np.asarray(active, dtype=bool)
        self.weights[~active] = np.maximum(0., self.weights[~active]-self.decrement)
        self.weights[self.weights < 1e-10] = 0.
        self.weights[active] = 1.
        self.targets[active] = targets[active]
        self.targets[self.weights == 0] = 0.
        return (self.weights > 0).astype(np.int32), self.targets.copy(), self.weights.copy()

    def pending(self):
        return int(((self.weights > 0) & (self.weights < 1)).sum())
