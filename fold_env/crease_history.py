"""Geometric crease-history proxy with a fixed curvature hysteresis threshold.

It observes every physical substep, not every policy step. This is an observation
feature only; it does not reproduce scored-paper native plasticity parameters.
The simulator's native material state remains authoritative and is checkpointed
separately. Keep this proxy definition consistent in teacher and policy inputs.
"""

import numpy as np


def wrap(a):
    return (a+np.pi) % (2*np.pi)-np.pi


class CreaseHistory:
    def __init__(self, rest, faces, sample_uv):
        adjacent = {}
        for tri in faces:
            for i in range(3):
                e = tuple(sorted((int(tri[i]), int(tri[(i+1) % 3]))))
                adjacent.setdefault(e, []).append(int(tri[(i+2) % 3]))
        self.stencils = np.array(sorted([min(o), e[0], e[1], max(o)]
                                       for e, o in adjacent.items() if len(o) == 2))
        x0, x1, x2, x3 = np.asarray(rest)[self.stencils].transpose(1, 0, 2)
        length = np.linalg.norm(x2-x1, axis=1)
        area = (np.linalg.norm(np.cross(x1-x0, x2-x0), axis=1)
                + np.linalg.norm(np.cross(x2-x3, x1-x3), axis=1))/2
        self.threshold = 200*area/(3*length)
        self.rest_angles, _ = self.angles(rest)
        self.initial_angles = self.rest_angles.copy()
        centers = ((x1+x2)/2)[:, [0, 2]]
        # Nearest material hinge for each fixed sample; IDs do not change in time.
        self.sample_edges = np.linalg.norm(np.asarray(sample_uv)[:, None]-centers, axis=-1).argmin(axis=1)

    def angles(self, positions):
        x0, x1, x2, x3 = np.asarray(positions)[self.stencils].transpose(1, 0, 2)
        n1, n2 = np.cross(x1-x0, x2-x0), np.cross(x2-x3, x1-x3)
        n1sq, n2sq = (n1*n1).sum(axis=1), (n2*n2).sum(axis=1)
        denom = np.sqrt(n1sq*n2sq)
        scale1=((x1-x0)**2).sum(axis=1)*((x2-x0)**2).sum(axis=1)
        scale2=((x2-x3)**2).sum(axis=1)*((x1-x3)**2).sum(axis=1)
        valid = (scale1>0) & (scale2>0) & (n1sq > 1e-12*scale1) & (n2sq > 1e-12*scale2) & (denom > 0)
        cosine = np.divide((n1*n2).sum(axis=1), denom, out=np.ones_like(denom), where=denom > 0)
        theta = np.arccos(np.clip(cosine, -1, 1))
        theta[(np.cross(n2, n1)*(x1-x2)).sum(axis=1) < 0] *= -1
        return theta, valid

    def update(self, positions):
        angle, valid = self.angles(positions)
        delta = wrap(angle-self.rest_angles)
        slip = np.maximum(abs(delta)-self.threshold, 0)
        active = valid & (slip > 1e-6)
        self.rest_angles[active] = wrap(self.rest_angles[active]+np.sign(delta[active])*slip[active])
        return self.features()

    def features(self):
        return wrap(self.rest_angles-self.initial_angles)[self.sample_edges]

    def restore(self, rest_angles):
        rest_angles = np.asarray(rest_angles)
        if rest_angles.shape != self.rest_angles.shape or not np.isfinite(rest_angles).all():
            raise ValueError('Invalid crease history checkpoint')
        self.rest_angles = rest_angles.copy()
