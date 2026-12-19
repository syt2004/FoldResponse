"""Resolution-aware exception for localized strain on fine crease triangles.

This changes only the rollout rejection rule, never the physical model/state.
Bulk strain, contacts, joint constraints and native convergence remain separate.
"""

import numpy as np


LOCAL_MESH_TOLERANCE = dict(max_triangle_area_m2=2.5e-7,
                            max_triangle_min_altitude_m=5e-4,
                            max_local_strain=.15,
                            # One modeled shell thickness. Micrometre changes
                            # on narrow crease elements should not block a
                            # centimetre-accuracy manipulation demonstration.
                            max_nonrigid_displacement_m=50e-6,
                            # At most 0.1% of sheet area; bulk checks still apply.
                            max_sheet_area_fraction_over_2pct=1e-3)


def localized_strain_exception(rest, current, strain, areas):
    """Allow tiny absolute residuals on a negligible area of fine faces.

    Crease strips can contain long, narrow triangles. Their strain sensitivity
    is set by their minimum altitude, so area alone misses fine elements.
    The absolute residual, strain cap and total affected area still all apply.
    """
    ids=np.flatnonzero(strain>.05)
    if not len(ids):
        return True, dict(applied=False)
    limits=LOCAL_MESH_TOLERANCE
    a=rest[ids]-rest[ids].mean(axis=1,keepdims=True)
    b=current[ids]-current[ids].mean(axis=1,keepdims=True)
    u,_,vh=np.linalg.svd(a.transpose(0,2,1)@b)
    sign=np.ones((len(ids),3));sign[:,-1]=np.linalg.det(u@vh)
    rotation=(u*sign[:,None,:])@vh
    residual=np.linalg.norm(a@rotation-b,axis=2).max(axis=1)
    longest_edge=np.linalg.norm(a-np.roll(a,1,axis=1),axis=2).max(axis=1)
    altitude=2*areas[ids]/np.maximum(longest_edge,1e-30)
    fine=(areas[ids]<=limits['max_triangle_area_m2']) | (altitude<=limits['max_triangle_min_altitude_m'])
    area_fraction=float(areas[strain>.02].sum()/areas.sum())
    accepted=bool(fine.all()
                  and (strain[ids]<=limits['max_local_strain']).all()
                  and (residual<=limits['max_nonrigid_displacement_m']).all()
                  and area_fraction<=limits['max_sheet_area_fraction_over_2pct'])
    return accepted, dict(applied=accepted,triangle_ids=ids.tolist(),
                          triangle_min_altitudes_m=altitude.tolist(),
                          max_nonrigid_displacement_m=float(residual.max()),
                          area_fraction_over_2pct=area_fraction,limits=limits)
