"""Optional teacher-only material targets from the frozen training references.

Small faces may have fewer than three observation samples. Barycentric queries
on the source crease graph avoid inventing an affine fit for those faces.
This module computes references only; it never changes simulated paper.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from fold_env.pureland_reference import geometry, sample_geometry


def aligned_material_targets(geo, sample_uv, target_positions, query_uv):
    sample_uv = np.asarray(sample_uv, dtype=float)
    target = np.asarray(target_positions, dtype=float)
    query_uv = np.asarray(query_uv, dtype=float)
    if (sample_uv.ndim != 2 or sample_uv.shape[1] != 2
            or target.shape != (len(sample_uv), 3)
            or query_uv.ndim != 2 or query_uv.shape[1] != 2
            or not all(np.isfinite(v).all() for v in (sample_uv, target, query_uv))):
        raise ValueError('Invalid material target query')
    # Inverse of the compiler's canonical diamond placement.
    rotation2 = np.array([[1., 1.], [-1., 1.]])/np.sqrt(2)
    reference, _ = sample_geometry(geo, sample_uv @ rotation2)
    center, target_center = reference.mean(0), target.mean(0)
    u, singular, vh = np.linalg.svd((reference-center).T @ (target-target_center))
    if singular[1] < 1e-12:
        raise ValueError('Reference target alignment is underdetermined')
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vh)]) @ vh
    error = float(np.linalg.norm((reference-center) @ rotation+target_center-target, axis=1).max())
    if error > 3e-5:
        raise ValueError('Reference geometry does not match the current goal')
    values, _ = sample_geometry(geo, query_uv @ rotation2)
    return (values-center) @ rotation+target_center, error


def load_reference_material_targets(task, index, goal, query_uv, root):
    root = Path(root)
    directory = root/'outputs/tasks/pureland27_v1'
    protocol_path = directory/'protocol.json'
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest(protocol_path) != protocol_path.with_suffix('.sha256').read_text().strip():
        raise ValueError('Frozen work protocol changed')
    protocol = json.loads(protocol_path.read_text())
    work = task.metadata['task']
    if work not in protocol['train_works'] or work in protocol['test_works']:
        raise ValueError('Reference teacher targets are restricted to training works')
    entry = protocol['works'][work]
    source = root/entry['rows']
    if not entry['robot_collection_allowed'] or digest(source) != entry['sha256']:
        raise ValueError('Unverified training reference')
    operation = task.metadata['operations'][index]
    if (task.metadata['schema'] != 'pureland_goals_v2'
            or goal.name != operation['name'] or goal.operation != operation['operation']):
        raise ValueError('Reference operation differs from the current goal')
    step = operation['tutorial_step']
    rows = json.loads(source.read_text())
    targets, error = aligned_material_targets(
        geometry(rows[step-1]), task.sample_uv, goal.target_positions, query_uv)
    evidence = dict(work=work, operation=index, tutorial_step=step,
                    source=str(source.resolve()), source_sha256=entry['sha256'],
                    protocol_sha256=digest(protocol_path),
                    goal_sample_max_error_m=error, queried_vertices=len(targets),
                    scope='Teacher target interpolation only; no paper-state assignment')
    return targets, evidence


def aligned_fixed_vertices(before, after, sample_uv, targets, fixed, moving, query_uv):
    """Classify actual execution motion, including a complementary half-turn.

    Align the preceding geometry using stationary material, and the next
    geometry using the entire declared goal. Both fits must be exact. This
    leaves crease vertices stationary instead of blindly inverting membership.
    """
    fixed=np.asarray(fixed,dtype=bool);moving=np.asarray(moving,dtype=bool)
    sample_uv=np.asarray(sample_uv);targets=np.asarray(targets)
    previous_samples,_=aligned_material_targets(before,sample_uv[fixed],targets[fixed],sample_uv)
    if not np.array_equal(np.linalg.norm(targets-previous_samples,axis=1)>2e-5,moving):
        raise ValueError('Execution reference moving membership differs from goal')
    previous,_=aligned_material_targets(before,sample_uv[fixed],targets[fixed],query_uv)
    following,_=aligned_material_targets(after,sample_uv,targets,query_uv)
    return np.linalg.norm(following-previous,axis=1)<=2e-5


def load_reference_fixed_vertices(task, index, goal, query_uv, root):
    """Exact fixed material for the declared normal or complementary execution."""
    _,evidence=load_reference_material_targets(task,index,goal,query_uv,root)
    if goal.operation not in ('fold','unfold'):
        raise ValueError('Exact fixed-material filter requires fold/unfold')
    rows=json.loads(Path(evidence['source']).read_text())
    step=evidence['tutorial_step']
    before,after=geometry(rows[step-2]),geometry(rows[step-1])
    fixed=aligned_fixed_vertices(before,after,task.sample_uv,goal.target_positions,
                                 goal.fixed,goal.moving,query_uv)
    evidence.update(scope='Diagnostic fixture eligibility filter only; no paper position targets or state assignment',
                    fixed_vertices=int(fixed.sum()),moving_vertices=int((~fixed).sum()),
                    motion_threshold_m=2e-5,
                    complementary_execution=not np.array_equal(goal.moving,task.arrays['moving'][index]))
    return fixed,evidence


def filter_inconsistent_fixed_vertices(goal, samples, material_targets, vertices, fixed, limit_m):
    """Opt-in fixture eligibility filter; never move vertices or anchor targets."""
    samples=np.asarray(samples,dtype=float)
    target=np.asarray(goal.target_positions,dtype=float)
    material_targets=np.asarray(material_targets,dtype=float)
    vertices=np.asarray(vertices,dtype=float)
    fixed=np.asarray(fixed)
    selected=np.asarray(goal.fixed,dtype=bool)
    if (isinstance(limit_m,bool) or not np.isfinite(limit_m) or not 0.<limit_m<=.04
            or samples.shape!=target.shape or samples.ndim!=2 or samples.shape[1]!=3
            or selected.shape!=(len(samples),) or selected.sum()<3
            or vertices.ndim!=2 or vertices.shape[1]!=3
            or material_targets.shape!=vertices.shape
            or fixed.dtype!=np.bool_ or fixed.shape!=(len(vertices),)
            or not all(np.isfinite(x).all() for x in (samples,target,vertices,material_targets))):
        raise ValueError('Invalid fixed-support consistency filter inputs')
    tc,pc=target[selected].mean(0),samples[selected].mean(0)
    u,singular,vh=np.linalg.svd((target[selected]-tc).T@(samples[selected]-pc))
    if singular[1]<1e-12:
        raise ValueError('Fixed-support alignment is underdetermined')
    rotation=u@np.diag([1.,1.,np.linalg.det(u@vh)])@vh
    error=np.linalg.norm(vertices-((material_targets-tc)@rotation+pc),axis=1)
    keep=fixed&(error<=limit_m)
    return keep,dict(version='observed_fixed_support_consistency_v1',limit_m=float(limit_m),
                     excluded_fixed_vertex_ids=np.flatnonzero(fixed&~keep).tolist(),
                     maximum_reference_error_m=float(error.max()),
                     scope='Boundary eligibility only; anchor targets stay at observed positions')
