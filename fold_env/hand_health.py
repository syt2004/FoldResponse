"""Explicit affine acceptance and diagnostics, separating declared meshless proxies."""
import numpy as np


def meshless_proxy_mask(metadata):
    return np.array([[b.get('meshless_proxy') is True and
        b.get('collision_vertices')==0 and b.get('collision_triangles')==0 and
        b.get('volume_is_reference') is True for b in hand['bodies']]
        for hand in metadata],dtype=bool)


def affine_acceptance(transforms, surface_limit, proxy_mask=None, proxy_limit=None):
    strain=abs(np.linalg.svd(np.asarray(transforms)[:,:,:3,:3],compute_uv=False)-1).max(axis=2)
    limits=np.full(strain.shape,surface_limit)
    if proxy_limit is not None:
        if (not np.isfinite(proxy_limit) or not surface_limit<=proxy_limit<=.05 or
                proxy_mask is None or np.asarray(proxy_mask).shape!=strain.shape):
            raise ValueError('Invalid explicit meshless proxy acceptance')
        limits[np.asarray(proxy_mask,dtype=bool)]=proxy_limit
    mask=np.zeros(strain.shape,dtype=bool) if proxy_mask is None else np.asarray(proxy_mask,dtype=bool)
    return bool(np.isfinite(strain).all() and np.all(strain<=limits)),dict(
        hand_affine_strain=float(strain.max()),
        hand_surface_affine_strain=(float(strain[~mask].max()) if (~mask).any() else 0.) if proxy_mask is not None else None,
        hand_proxy_affine_strain=(float(strain[mask].max()) if mask.any() else 0.) if proxy_mask is not None else None)


def contact_pair_summary(topology, energy, hand_ranges, paper_range):
    """Group native active contact stencils by participating bodies.

    Energy is the solver's contact potential, not a force measurement.
    Unknown geometry remains visible rather than being attributed to paper.
    """
    topology = np.asarray(topology)
    energy = np.asarray(energy).reshape(-1)
    labels = np.full(topology.shape, 'other', dtype=object)
    low, high = paper_range
    labels[(topology >= low) & (topology < high)] = 'paper'
    for side, ranges in hand_ranges.items():
        for body, (low, high) in enumerate(ranges):
            labels[(topology >= low) & (topology < high)] = f'{side}:{body}'
    groups = {}
    for row, value in zip(labels, energy, strict=True):
        if not np.isfinite(value) or value <= 0:
            continue
        key = tuple(sorted(set(row)))
        entry = groups.setdefault(key, dict(bodies=list(key), count=0, energy_sum=0., energy_max=0.))
        entry['count'] += 1
        entry['energy_sum'] += float(value)
        entry['energy_max'] = max(entry['energy_max'], float(value))
    return sorted(groups.values(), key=lambda row: row['energy_sum'], reverse=True)


def affine_failure_detail(observation, sides, frame, limit=.01):
    transforms=np.asarray(observation['hand_transforms'])
    singular=np.linalg.svd(transforms[:,:,:3,:3],compute_uv=False)
    strain=abs(singular-1).max(axis=2)
    worst=np.argsort(strain.ravel())[-5:][::-1]
    bodies=[]
    for flat in worst:
        hand,body=np.unravel_index(int(flat),strain.shape)
        bodies.append(dict(side=sides[hand],body_index=int(body),
                           strain=float(strain[hand,body]),
                           singular_values=singular[hand,body].tolist()))
    return dict(frame=int(frame),acceptance_limit=limit,worst_bodies=bodies,
                scope='Rejected solver frame for diagnosis only; not a valid trajectory observation.',
                invalid_state_for_diagnostics_only={key:np.asarray(observation[key]).tolist()
                    for key in ('hand_transforms','paper_positions','joint_positions','targets')})
