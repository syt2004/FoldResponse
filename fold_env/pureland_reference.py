"""Inspect public flat states without pretending they are robot trajectories."""
import json
import numpy as np
from fold_env.tasks import MaterialSampler


def material_sample_layout():
    """Uniform interior plus a fixed corner stencil, shared by every work.

    Layered tips can map symmetric grid points onto one line. The corner
    stencil retains finite-area anchors without task-specific sample choices.
    """
    interior=[[x,z] for z in np.linspace(-.195,.195,21) for x in np.linspace(-.195,.195,21)]
    corners=[[sx*x,sz*z] for sx in (-1,1) for sz in (-1,1)
             for x in (.183,.191,.199) for z in (.183,.191,.199)]
    return np.array(interior+corners)


def triangulate_face(material, face):
    """Ear-clip a simple material polygon, including concave source faces."""
    ids = list(face)
    points = material[ids]
    signed = np.cross(points, np.roll(points, -1, axis=0)).sum()
    if signed < 0:
        ids.reverse()
    result = []
    while len(ids) > 3:
        found = False
        for i in range(len(ids)):
            a, b, c = ids[i-1], ids[i], ids[(i+1) % len(ids)]
            pa, pb, pc = material[[a, b, c]]
            area = np.cross(pb-pa, pc-pa)
            if area <= 1e-12:
                continue
            remaining = [j for j in ids if j not in (a, b, c)]
            q = material[remaining]
            inside = ((np.cross(pb-pa, q-pa) >= -1e-12) &
                      (np.cross(pc-pb, q-pb) >= -1e-12) &
                      (np.cross(pa-pc, q-pc) >= -1e-12))
            if inside.any():
                continue
            result.append([a, b, c])
            ids.pop(i)
            found = True
            break
        if not found:
            # Exact collinear subdivisions carry no material area.
            for i in range(len(ids)):
                p = material[[ids[i-1], ids[i], ids[(i+1) % len(ids)]]]
                if abs(np.cross(p[1]-p[0], p[2]-p[0])) <= 1e-12:
                    ids.pop(i)
                    found = True
                    break
        if not found:
            raise ValueError('Non-simple or numerically degenerate material polygon')
    p = material[ids]
    if abs(np.cross(p[1]-p[0], p[2]-p[0])) > 1e-12:
        result.append(ids)
    return result


def unfold_graph_to_flat(cp, material):
    """Reconstruct flat positions from FOLD material faces and fold angles.

    Some public flat-folder outputs simplify the graph and no longer share
    vertex indices with cp.fold. Never index such an output with cp indices.
    Propagate planar isometries across the actual shared material edges.
    """
    faces = cp['faces_vertices']
    edge_faces = {}
    for i, face in enumerate(faces):
        for a, b in zip(face, face[1:]+face[:1]):
            edge_faces.setdefault(tuple(sorted((a, b))), []).append(i)
    angles = {tuple(sorted(edge)): angle for edge, angle in
              zip(cp['edges_vertices'], cp['edges_foldAngle'])}
    transforms = {0: np.eye(3)}
    queue = [0]
    while queue:
        i = queue.pop(0)
        face = faces[i]
        for a, b in zip(face, face[1:]+face[:1]):
            edge = tuple(sorted((a, b)))
            around = edge_faces[edge]
            if len(around) > 2:
                raise ValueError('Nonmanifold public crease graph')
            if len(around) != 2:
                continue
            j = next(x for x in around if x != i)
            angle = angles[edge]
            if min(abs(angle), abs(abs(angle)-180)) > 1e-5:
                raise ValueError('Non-flat public fold angle')
            reflection = np.eye(3)
            if abs(angle) > 90:
                axis = material[b]-material[a]
                axis /= np.linalg.norm(axis)
                reflection[:2, :2] = 2*np.outer(axis, axis)-np.eye(2)
                reflection[:2, 2] = material[a]-reflection[:2, :2]@material[a]
            candidate = transforms[i] @ reflection
            if j not in transforms:
                transforms[j] = candidate
                queue.append(j)
            else:
                points = np.c_[material[faces[j]], np.ones(len(faces[j]))]
                mismatch = np.linalg.norm(points @ (candidate-transforms[j]).T, axis=1).max()
                if mismatch > 3e-5:
                    raise ValueError(f'Inconsistent flat-fold graph cycle: {mismatch}')
    if len(transforms) != len(faces):
        raise ValueError('Disconnected public material faces')
    accumulated = np.zeros_like(material)
    counts = np.zeros(len(material))
    values = []
    for i, face in enumerate(faces):
        value = (np.c_[material[face], np.ones(len(face))] @ transforms[i].T)[:, :2]
        accumulated[face] += value
        counts[face] += 1
        values.append((face, value))
    if (counts == 0).any():
        raise ValueError('Unused public material vertex')
    positions = accumulated/counts[:, None]
    error = max(np.linalg.norm(positions[face]-value, axis=1).max() for face, value in values)
    if error > 3e-5:
        raise ValueError(f'Flat graph vertex inconsistency: {error}')
    return positions, float(error)


def geometry(row, paper_size=.4):
    cp = json.loads(row['cp.fold'])
    flat = json.loads(row['flat_folder'])
    if not flat.get('compilation_success'):
        raise ValueError('Public flat-folder compilation failed')
    material = (np.asarray(cp['vertices_coords'], float)[:, :2] - .5) * paper_size
    spatial = (np.asarray(flat['Vf'], float)[:, :2] - .5) * paper_size
    unsnapped = material.copy()
    for boundary in (-paper_size / 2, paper_size / 2):
        material[abs(material - boundary) < 1e-5] = boundary
    reconstruction = None
    if len(spatial) != len(material):
        spatial, error = unfold_graph_to_flat(cp, material)
        reconstruction = dict(reason='flat_folder and cp.fold vertex counts differ',
                              method='material_face_graph_isometries', maximum_vertex_error_m=error,
                              original_flat_vertices=len(flat['Vf']), material_vertices=len(material))
    triangles, parents = [], []
    for face_id, face in enumerate(cp['faces_vertices']):
        for triangle in triangulate_face(material, face):
            triangles.append(triangle)
            parents.append(face_id)
    triangles = np.asarray(triangles, int)
    p = material[triangles]
    area = abs(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])).sum()/2
    if not np.isclose(area, paper_size**2, atol=2e-6, rtol=0):
        raise ValueError(f'Material face coverage invalid: {area}')
    rest = np.c_[material[:, 0], np.zeros(len(material)), material[:, 1]]
    positions = np.c_[spatial[:, 0], np.zeros(len(spatial)), spatial[:, 1]]
    return dict(cp=cp, flat=flat, material=material, rest=rest, positions=positions,
                triangles=triangles, parents=np.array(parents), area=area, reconstruction=reconstruction,
                boundary_snap_m=float(abs(material-unsnapped).max()))


def sample_geometry(geo, uv):
    sampler = MaterialSampler(geo['rest'], geo['triangles'], uv)
    mapping = {tuple(t): p for t, p in zip(geo['triangles'], geo['parents'])}
    parents = np.array([mapping[tuple(t)] for t in sampler.indices])
    return sampler.sample(geo['positions']), parents


def classify_transition(before, after, threshold=2e-5):
    """A single rigid reflection is necessary, but not sufficient, for a fold.

    Flat references lose above/below trajectories. Identical positions cannot
    disambiguate a view change, physical flip, or an unrecorded fold-unfold.
    """
    distance = np.linalg.norm(after-before, axis=1)
    moving = distance > threshold
    result = dict(moving_samples=int(moving.sum()), fixed_samples=int((~moving).sum()),
                  maximum_displacement_m=float(distance.max()),
                  physical_execution_verified=False)
    if not moving.any():
        return dict(result, kind='unchanged_geometry_requires_orientation_annotation')
    if moving.sum() < 3:
        return dict(result, kind='undersampled_moving_region')
    # Displacement normals determine a reflection even when multiple layers
    # put the moving samples at the same two spatial points (sloth's small tip).
    # An unconstrained affine fit is then ill-conditioned and invents stretch.
    displacement = (after-before)[moving][:, [0,2]]
    _, _, directions = np.linalg.svd(displacement, full_matrices=False)
    normal2 = directions[0]
    axis2 = np.array([-normal2[1], normal2[0]])
    axis = np.array([axis2[0],0.,axis2[1]])
    origin = (before[moving]+after[moving]).mean(axis=0)/2
    reflected = 2*((before[moving]-origin)@axis)[:,None]*axis-(before[moving]-origin)+origin
    reflection_error = np.linalg.norm(reflected-after[moving],axis=1).max()
    if reflection_error <= threshold:
        if np.cross(axis,before[moving].mean(axis=0)-origin)[1] < 0:
            axis = -axis
        kind = 'single_reflection_fold_or_unfold' if (~moving).sum()>=3 else 'whole_sheet_flip_candidate'
        return dict(result,kind=kind,axis=axis.tolist(),origin=origin.tolist(),
                    half_turn_error_m=float(reflection_error),fit='displacement_normal')
    design = np.c_[before[moving][:, [0, 2]], np.ones(moving.sum())]
    matrix, _, rank, _ = np.linalg.lstsq(design, after[moving][:, [0, 2]], rcond=None)
    residual = np.linalg.norm(design @ matrix-after[moving][:, [0, 2]], axis=1)
    result.update(affine_rank=int(rank), affine_error_m=float(residual.max()),
                  determinant=float(np.linalg.det(matrix[:2])))
    if rank < 3:
        return dict(result, kind='degenerate_moving_region')
    if residual.max() > threshold or not np.allclose(matrix[:2].T @ matrix[:2], np.eye(2), atol=2e-3):
        return dict(result, kind='multiple_actions_or_reference_alignment_required')
    if np.linalg.det(matrix[:2]) > 0:
        return dict(result, kind='rigid_reorientation')
    values, vectors = np.linalg.eigh((matrix[:2] + matrix[:2].T)/2)
    axis2 = vectors[:, np.argmax(values)]
    axis = np.array([axis2[0], 0., axis2[1]])
    origin = (before[moving]+after[moving]).mean(axis=0)/2
    if np.cross(axis, before[moving].mean(axis=0)-origin)[1] < 0:
        axis = -axis
    # Finite axis constraint also rejects a glide reflection.
    predicted = 2 * ((before[moving]-origin) @ axis)[:, None] * axis - (before[moving]-origin)+origin
    error = np.linalg.norm(predicted-after[moving], axis=1).max()
    result.update(axis=axis.tolist(), origin=origin.tolist(), half_turn_error_m=float(error))
    if error > threshold:
        return dict(result, kind='glide_or_alignment_required')
    kind = 'single_reflection_fold_or_unfold' if (~moving).sum() >= 3 else 'whole_sheet_flip_candidate'
    return dict(result, kind=kind)
