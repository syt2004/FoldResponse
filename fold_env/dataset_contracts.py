"""Resolve common control units without inventing common scene physics."""
import copy
import hashlib
import json
from numbers import Real

import numpy as np


def _native_control(physics, control_stride):
    """Extract control units only; this is never a simulator configuration."""
    if (isinstance(control_stride, (bool, np.bool_)) or not isinstance(control_stride, Real)
            or not np.isfinite(control_stride) or control_stride < 1
            or int(control_stride) != control_stride):
        raise ValueError('Control stride must be a positive integer')
    try:
        dt, frame_skip = physics['dt'], physics['frame_skip']
        scale = np.asarray(physics['action_scale'], dtype=float)
        valid = (np.isfinite(dt) and dt > 0 and frame_skip == 1
                 and scale.shape == (56,) and np.isfinite(scale).all() and np.all(scale > 0))
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError('Expected positive native dt, frame_skip=1 and 56 action units')
    return dict(dt=dt, frame_skip=frame_skip, action_scale=physics['action_scale'],
                control_stride=int(control_stride), policy_period_seconds=dt*control_stride)


def policy_control_contract(environment, control_stride):
    """Revalidate saved common units against every full episode contract.

    Legacy checkpoints keep their original global environment contract. New
    checkpoints contain only common control units here, not common physics.
    """
    if environment.get('physical_contract_mode') != 'per_episode':
        return environment['env_kwargs']
    if environment.get('env_kwargs') != {}:
        raise ValueError('Per-episode data must not imply one common scene configuration')
    episodes = environment.get('episode_contracts')
    if not isinstance(episodes, dict) or not episodes:
        raise ValueError('Per-episode policy is missing its complete episode contracts')
    common = environment.get('control_contract')
    for name, physics in episodes.items():
        if _native_control(physics, control_stride) != common:
            raise ValueError('Saved control_contract differs from episode units or policy stride: '+name)
    return copy.deepcopy(common)


def deployment_physics_contract(environment, *, episode=None, actual_physics=None):
    """Require an explicit scene and full matching runtime physics for new data.

    Selecting an episode does not establish that a running simulator matches it.
    A deployment caller must supply its actual full physics contract separately.
    """
    if environment.get('physical_contract_mode') != 'per_episode':
        if episode is not None:
            raise ValueError('Deployment episode selection requires per_episode physics')
        expected = environment['env_kwargs']
    else:
        if episode is None:
            raise ValueError('Per-episode policy requires an explicit deployment_episode and '
                             'matching actual deployment_physics; common control units do not select scene physics')
        episodes = environment.get('episode_contracts', {})
        if episode not in episodes:
            raise ValueError('Unknown deployment_episode: '+str(episode))
        expected = episodes[episode]
        if actual_physics is None:
            raise ValueError('Per-episode policy requires actual deployment_physics matching the '
                             'selected episode; a training contract alone is not runtime evidence')
    if actual_physics is not None and actual_physics != expected:
        raise ValueError('Actual deployment physics differ from the selected policy physics contract')
    return copy.deepcopy(expected)


def resolve_control_contracts(data, environment, control_stride):
    """Return common units and complete per-demo physics for the reviewed format.

    Every recorded transition is one native step. A shared policy stride thus
    has one physical duration only when dt, frame_skip and action units agree.
    """
    if control_stride < 1 or int(control_stride) != control_stride:
        raise ValueError('Control stride must be a positive integer')
    if (data.attrs.get('physical_contract_mode') != 'per_episode'
            or environment.get('physical_contract_mode') != 'per_episode'):
        raise ValueError('Per-episode physical-contract mode is inconsistent')
    if environment.get('env_kwargs') != {}:
        raise ValueError('Per-episode data must not imply one common scene configuration')
    common, contracts = None, {}
    for name, episode in data.items():
        contract = json.loads(episode.attrs['physics_contract'])
        digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        if episode.attrs['physics_contract_id'] != digest:
            raise ValueError('Per-episode physical-contract fingerprint differs: '+name)
        meta = json.loads(episode.attrs['source_metadata_json'])
        control = _native_control(contract, control_stride)
        if any(meta[key] != contract[key] for key in ('dt', 'frame_skip', 'action_scale')):
            raise ValueError('Recorded control units differ from per-episode contract: '+name)
        if common is not None and control != common:
            raise ValueError('Episode dt, action units or physical control stride differ')
        common = control
        contracts[name] = contract
    if common is None:
        raise ValueError('No per-episode physical contracts')
    return common, contracts
