"""Optional measured inter-hand clearance for free, learned-open hands.

This changes wrist velocity only. It never disables native contacts, moves paper,
changes attachments, or chooses finger targets. Vertex proximity is a practical
guard signal, not a certificate of continuous triangle separation.
"""
import itertools
import numpy as np
from scipy.spatial import cKDTree

OPEN_HAND_SEPARATION_V1=dict(version='measured_open_hand_mesh_v1',
    clearance_m=.02, activation_band_m=.01, separation_speed_m_s=.04)


class OpenHandSeparation:
    def __init__(self, vertices, scale, limits, config):
        if config!=OPEN_HAND_SEPARATION_V1:raise ValueError('Unknown hand separation contract')
        self.vertices=vertices;self.scale=np.asarray(scale);self.limits=limits;self.config=config
        self.bounds={side:[np.array(list(itertools.product(*zip(v.min(0),v.max(0)))))
                           if len(v) else np.empty((0,3)) for v in parts]
                     for side,parts in vertices.items()}
        self.active=False;self.events=[];self.corrected_steps=0

    def apply(self, action, raw, holds, intended, step):
        result=np.asarray(action,dtype=float).copy()
        poses=np.asarray(raw['hand_transforms']);q=np.asarray(raw['joint_positions'])
        eligible=np.array([not holds[side] and max(abs(q[h]).max(),
            abs(np.asarray(intended)[h*38+16:h*38+38]).max())<=np.deg2rad(15)
            for h,side in enumerate(('left','right'))])
        changed=False;distance=None
        if eligible.any():
            def cloud(parts,h):
                return np.concatenate([v@tf[:3,:3].T+tf[:3,3]
                    for v,tf in zip(parts,poses[h],strict=True) if len(v)])
            boxes=[cloud(self.bounds[side],h) for h,side in enumerate(('left','right'))]
            gap=np.maximum(0.,np.maximum(boxes[0].min(0)-boxes[1].max(0),
                                         boxes[1].min(0)-boxes[0].max(0)))
            threshold=self.config['clearance_m']+self.config['activation_band_m']
            if np.linalg.norm(gap)<threshold:
                points=[cloud(self.vertices[side],h) for h,side in enumerate(('left','right'))]
                tree=cKDTree(points[1])
                # Only distances inside the existing activation band affect
                # control. This is an exact bounded query, not mesh sampling.
                distances,indices=tree.query(points[0],workers=1,distance_upper_bound=threshold)
                i=int(distances.argmin());distance=float(distances[i])
                if not np.isfinite(distance):
                    # Preserve the exact old distance in the rare exit event;
                    # inactive far hands need no unbounded all-vertex search.
                    distance=float(tree.query(points[0],workers=1)[0].min()) if self.active else None
                if distance is not None and distance<threshold:
                    centers=poses[1,0,:3,3]-poses[0,0,:3,3]
                    normal=points[1][indices[i]]-points[0][i]
                    if np.linalg.norm(normal)<1e-8:normal=centers.copy()
                    if np.linalg.norm(normal)<1e-8:normal=np.array([1.,0.,0.])
                    normal/=np.linalg.norm(normal)
                    if normal@centers<0:normal=-normal
                    velocities=np.stack([result[h*28:h*28+3]*self.scale[h*28:h*28+3] for h in range(2)])
                    required=min(self.config['separation_speed_m_s'],
                                 max(0.,5*(self.config['clearance_m']-distance)))
                    closing=float((velocities[1]-velocities[0])@normal)
                    if closing<required:
                        correction=(required-closing)/eligible.sum()
                        for h in range(2):
                            if not eligible[h]:continue
                            velocity=velocities[h]+(-1 if h==0 else 1)*correction*normal
                            velocity*=min(1.,self.limits['wrist_m_s']/max(np.linalg.norm(velocity),1e-12))
                            result[h*28:h*28+3]=velocity/self.scale[h*28:h*28+3]
                        changed=True
                    # Rotation of an extended free finger can close the gap even
                    # when wrist translation is safe. Hold only the eligible wrist.
                    for h in range(2):
                        if eligible[h] and np.any(result[h*28+3:h*28+6]):
                            result[h*28+3:h*28+6]=0.;changed=True
        if changed!=self.active:
            self.events.append(dict(step=step,event='hand_separation_begin' if changed else 'hand_separation_end',
                                    vertex_distance_m=distance,eligible_hands=eligible.tolist()))
        self.active=changed;self.corrected_steps+=int(changed)
        if not np.isfinite(result).all() or abs(result).max()>1.+1e-8:
            raise ValueError('Hand separation exceeded physical action interface')
        return result
