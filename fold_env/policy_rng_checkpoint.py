"""Policy RNG artifacts tied to a verified native released-goal boundary.

These restore the stochastic policy stream only. Native state equivalence still
requires its own check; an RNG match is not a complete-work success claim.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


IDENTITY_KEYS=('work','next_operation','native_frame','policy_sha256','source_seed')


def state_digest(state):
    value=np.asarray(state)
    if value.dtype!=np.uint8 or value.ndim!=1 or not 0<len(value)<=65536:
        raise ValueError('Expected a nonempty one-dimensional uint8 generator state')
    return hashlib.sha256(value.tobytes()).hexdigest()


def write_rng_checkpoint(path, state, metadata):
    path=Path(path)
    if path.suffix!='.npy' or path.exists() or path.with_suffix('.json').exists():
        raise ValueError('Use a new .npy RNG artifact path')
    if any(key not in metadata for key in IDENTITY_KEYS) or metadata.get('goal_reset_expected') is not True:
        raise ValueError('RNG-only continuation requires an identified goal-reset boundary')
    digest=state_digest(state)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp.npy');np.save(temp,np.asarray(state),allow_pickle=False);temp.replace(path)
    manifest=dict(metadata,schema='released_goal_rng_v1',state_sha256=digest,
                  file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def read_rng_checkpoint(path, expected):
    path=Path(path);manifest=json.loads(path.with_suffix('.json').read_text())
    if (manifest.get('schema')!='released_goal_rng_v1' or
            manifest.get('goal_reset_expected') is not True):
        raise ValueError('Unsupported policy RNG boundary')
    for key in IDENTITY_KEYS:
        if key not in expected or manifest.get(key)!=expected[key]:
            raise ValueError('Policy RNG boundary differs: '+key)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['file_sha256']:
        raise ValueError('Policy RNG artifact was modified')
    state=np.load(path,allow_pickle=False)
    if state_digest(state)!=manifest['state_sha256']:
        raise ValueError('Policy RNG state digest differs')
    return state,manifest


def snapshot_actor_rng(actor):
    """Read without resetting history, smoothing, chunks, or random streams."""
    return dict(rng_state=actor.generator.get_state().numpy().copy(),
                last_goal=None if actor.last_goal is None else actor.last_goal.copy(),
                tick=int(actor.tick))
