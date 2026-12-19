"""Strict triangle-surface crossing screen; contact and containment need separate checks."""
import numpy as np


def _pierces(edges, triangle, epsilon):
    start, end = edges[:, 0], edges[:, 1]
    normal = np.cross(triangle[:, 1]-triangle[:, 0], triangle[:, 2]-triangle[:, 0])
    length = np.linalg.norm(normal, axis=1)
    good = length > 1e-15
    normal = normal/np.maximum(length[:, None], 1e-30)
    a = np.sum((start-triangle[:, 0])*normal, axis=1)
    b = np.sum((end-triangle[:, 0])*normal, axis=1)
    crossing = good & (((a > epsilon) & (b < -epsilon)) | ((a < -epsilon) & (b > epsilon)))
    fraction = np.divide(a, a-b, out=np.zeros_like(a), where=abs(a-b)>1e-30)
    point = start + fraction[:, None]*(end-start)
    u, v, w = triangle[:, 1]-triangle[:, 0], triangle[:, 2]-triangle[:, 0], point-triangle[:, 0]
    uu, uv, vv = np.sum(u*u, 1), np.sum(u*v, 1), np.sum(v*v, 1)
    wu, wv = np.sum(w*u, 1), np.sum(w*v, 1)
    determinant = uu*vv-uv*uv
    s = np.divide(vv*wu-uv*wv, determinant, out=np.zeros_like(uu), where=determinant>1e-30)
    t = np.divide(uu*wv-uv*wu, determinant, out=np.zeros_like(uu), where=determinant>1e-30)
    return crossing & (determinant>1e-30) & (s>=-1e-9) & (t>=-1e-9) & (s+t<=1+1e-9)


def strict_triangle_crossings(first, second, epsilon=1e-6, chunk=128):
    """Return intersecting triangle pairs. Empty results are NOT a solid clearance proof.

    Coplanar contact, tangency, fully enclosed triangles, and motion between
    sampled poses are deliberately outside this surface crossing screen.
    """
    first, second = np.asarray(first, float), np.asarray(second, float)
    if (first.ndim!=3 or first.shape[1:]!=(3,3) or second.ndim!=3 or second.shape[1:]!=(3,3)
            or not np.isfinite(first).all() or not np.isfinite(second).all()
            or not np.isfinite(epsilon) or epsilon<0 or chunk<1):
        raise ValueError('Expected finite triangle meshes and nonnegative crossing tolerance')
    if not len(first) or not len(second):return np.empty((0,2),dtype=int)
    lo, hi = second.min(1), second.max(1)
    output=[]
    for offset in range(0,len(first),chunk):
        a=first[offset:offset+chunk]
        candidate=((a.min(1)[:,None]<=hi).all(2)&(lo<=a.max(1)[:,None]).all(2))
        i,j=np.nonzero(candidate)
        if not len(i):continue
        x,y=a[i],second[j];hit=np.zeros(len(i),dtype=bool)
        for edge in range(3):
            hit|=_pierces(x[:,[edge,(edge+1)%3]],y,epsilon)
            hit|=_pierces(y[:,[edge,(edge+1)%3]],x,epsilon)
        if hit.any():output.append(np.stack([i[hit]+offset,j[hit]],axis=1))
    return np.concatenate(output) if output else np.empty((0,2),dtype=int)
