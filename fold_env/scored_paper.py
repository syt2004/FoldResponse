"""Optional pre-scored sheet: stiff panels and compliant, plastic crease bands.

This is an explicit fabrication aid derived from the supplied crease pattern.
It changes rest material parameters only, never vertex positions/rest angles.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


def score_profile(path):
    data = json.loads(Path(path).read_text())
    parameters = data.get('scoring_parameters', {})
    if set(parameters)-{'crease_yield_curvature', 'self_friction', 'self_contact', 'membrane_youngs_modulus_pa', 'strain_envelope'}:
        raise ValueError('Unknown scored-paper material parameter')
    crease_yield = float(parameters.get('crease_yield_curvature', 50.))
    if not np.isfinite(crease_yield) or crease_yield <= 0:
        raise ValueError('Crease yield curvature must be finite and positive')
    segments = np.asarray([s for op in data['operations']
                           for s in op['material_crease_segments']], dtype=float)
    if (segments.ndim != 3 or segments.shape[1:] != (2, 2)
            or not np.isfinite(segments).all()
            or (np.linalg.norm(segments[:, 1]-segments[:, 0], axis=1) < 1e-8).any()):
        raise ValueError('Scored paper requires finite nonzero material crease segments')
    digest = hashlib.sha256(segments.astype('<f8').tobytes()).hexdigest()
    profile = dict(version='scored_panels_v1', segments=segments.tolist(), sha256=digest,
                band_half_width_m=.0008, minimum_alignment_cos=.95,
                panel_bending_stiffness=.01, crease_bending_stiffness=.4e-3/24,
                panel_yield_curvature=1e6, crease_yield_curvature=crease_yield)
    if 'self_friction' in parameters:
        friction = float(parameters['self_friction'])
        if not np.isfinite(friction) or friction < 0:
            raise ValueError('Paper self-friction must be finite and nonnegative')
        profile['self_friction'] = friction
    if 'self_contact' in parameters:
        if not isinstance(parameters['self_contact'], bool):
            raise ValueError('Paper self-contact must be a boolean')
        profile['self_contact'] = parameters['self_contact']
    if 'membrane_youngs_modulus_pa' in parameters:
        youngs = float(parameters['membrane_youngs_modulus_pa'])
        if not np.isfinite(youngs) or youngs <= 0:
            raise ValueError('Paper membrane modulus must be finite and positive')
        profile['membrane_youngs_modulus_pa'] = youngs
    if 'strain_envelope' in parameters:
        if parameters['strain_envelope'] != 'compliant_sheet_5pct':
            raise ValueError('Unknown paper strain envelope')
        profile['strain_envelope'] = parameters['strain_envelope']
    return profile


def edge_parameters(rest, edges, profile):
    endpoints = np.asarray(rest)[np.asarray(edges)][:, :, [0, 2]]
    direction = endpoints[:, 1]-endpoints[:, 0]
    length = np.linalg.norm(direction, axis=1)
    if (length <= 0).any():
        raise ValueError('Scored paper has degenerate edges')
    direction /= length[:, None]
    midpoint = endpoints.mean(axis=1)
    scored = np.zeros(len(edges), dtype=bool)
    for start, end in np.asarray(profile['segments']):
        axis = end-start
        extent = np.linalg.norm(axis)
        axis /= extent
        projection = np.clip((midpoint-start)@axis, 0., extent)
        distance = np.linalg.norm(midpoint-start-projection[:, None]*axis, axis=1)
        scored |= ((distance <= profile['band_half_width_m'])
                   & (abs(direction@axis) >= profile['minimum_alignment_cos']))
    stiffness = np.where(scored, profile['crease_bending_stiffness'], profile['panel_bending_stiffness'])
    curvature = np.where(scored, profile['crease_yield_curvature'], profile['panel_yield_curvature'])
    # The native bending elastic slope is 2*kappa*L/h; theta_y=curvature*h.
    yield_stress = 2*stiffness*curvature*length
    return stiffness, yield_stress, scored
