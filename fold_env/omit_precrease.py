"""Explicit reference-plan simplification; never modifies a simulator state."""
import copy
import numpy as np

LEADING_SCORED_PRECREASE_V1 = 'leading_identity_cycles_on_scored_sheet_v1'


def omit_leading_identity_precreases(arrays, metadata):
    """Compile goal instructions for pre-scored paper, never a live state.

    This is a fabrication assumption, not equivalence of plastic material
    history. Final geometry and every remaining forming step stay intact.
    """
    result, meta = arrays, metadata
    removed = 0
    while True:
        kinds = [op['operation'] for op in meta['operations']]
        count = next((len(pattern) for pattern in (['fold','unfold'],
                     ['fold','fold','unfold','unfold'])
                     if len(kinds)>len(pattern) and kinds[:len(pattern)]==pattern), None)
        if count is None:
            break
        error = float(np.linalg.norm(result['states'][count]-result['states'][0],axis=-1).max())
        if not np.isfinite(error) or error>1e-6:
            break
        result,meta = _omit_identity_precrease(result,meta,0,kinds[:count])
        removed += count
    return result,meta,removed


def prepare_leading_precrease_task(directory, destination, scene_score, episode_metadata):
    """Use the same scoring asset already configured in the physical scene."""
    import hashlib
    import json
    import shutil
    from pathlib import Path
    from fold_env.scored_paper import score_profile
    directory,destination=Path(directory),Path(destination)
    if not scene_score or Path(scene_score).read_bytes()!=(directory/'scoring.json').read_bytes():
        raise ValueError('Precrease compilation requires the existing matching scored-sheet asset')
    profile=score_profile(scene_score)
    if profile['crease_bending_stiffness']>=profile['panel_bending_stiffness']:
        raise ValueError('Precrease compilation requires pre-scored compliant crease bands')
    with np.load(directory/'targets.npz') as archive:
        arrays=dict(archive)
    metadata=json.loads((directory/'operations.json').read_text())
    result,compiled,removed=omit_leading_identity_precreases(arrays,metadata)
    if not np.array_equal(result['states'][0],arrays['states'][0]) or not np.array_equal(result['states'][-1],arrays['states'][-1]):
        raise ValueError('Compiler changed initial or final target shape')
    record=dict(profile=LEADING_SCORED_PRECREASE_V1,source=str(directory.resolve()),
                removed_leading_operations=removed,original_operations=len(metadata['operations']),
                executed_operations=len(compiled['operations']),
                initial_target_unchanged=True,final_target_unchanged=True,
                scoring_sha256=hashlib.sha256(Path(scene_score).read_bytes()).hexdigest(),
                scope='Goal-plan simplification on existing pre-scored paper; no simulated steps or material-history equivalence claimed')
    if not removed:
        return directory,episode_metadata,record
    destination.mkdir(parents=True,exist_ok=False)
    np.savez(destination/'targets.npz',**result)
    (destination/'operations.json').write_text(json.dumps(compiled,indent=2)+'\n')
    shutil.copy2(directory/'scoring.json',destination/'scoring.json')
    meta=copy.deepcopy(episode_metadata)
    assistance=meta.get('operation_assistance',{})
    # Operation indices consumed by OrigamiTask and PolicyAssistance.
    # Other source metadata is retained as provenance.
    for key in ('small_panel_operations','single_panel_operations','reference_fixed_operations'):
        if key in assistance:assistance[key]=[i-removed for i in assistance[key] if i>=removed]
    choices=meta.get('teacher_fold_grip_plan')
    if choices and 'operations' in choices:
        choices['operations']={str(int(k)-removed):v for k,v in choices['operations'].items() if int(k)>=removed}
    record['source_operation_indices']=compiled['execution_simplification']['source_operation_indices']
    record['maximum_reference_return_error_m']=compiled['execution_simplification']['reference_return_error_m']
    return destination,meta,record


def omit_identity_pair(arrays, metadata, index):
    return _omit_identity_precrease(arrays, metadata, index, ['fold', 'unfold'])


def omit_identity_double_precrease(arrays, metadata, index):
    """Omit two precreases unfolded in either order, only if shape is unchanged."""
    return _omit_identity_precrease(arrays, metadata, index,
                                   ['fold', 'fold', 'unfold', 'unfold'])


def omit_batch08_precrease(arrays, metadata, work):
    """Remove only the declared leading identity pairs for these two works."""
    pairs = {'tulip_stem': 1, 'sunflower': 2}
    if work not in pairs or metadata.get('task') != work:
        raise ValueError('Batch-8 simplification requires matching tulip_stem or sunflower task')
    result, meta = arrays, metadata
    for _ in range(pairs[work]):
        result, meta = omit_identity_pair(result, meta, 0)
    return result, meta


def _omit_identity_precrease(arrays, metadata, index, kinds):
    operations=metadata['operations']
    count=len(kinds)
    if [op['operation'] for op in operations[index:index+count]]!=kinds:
        raise ValueError('Only an explicitly matched fold/unfold precrease sequence may be omitted')
    error=float(np.linalg.norm(arrays['states'][index+count]-arrays['states'][index],axis=-1).max())
    if not np.isfinite(error) or error>1e-6:
        raise ValueError('Precrease pair changes the reference shape')
    keep=[i for i in range(len(operations)) if not index<=i<index+count]
    result={}
    for key,value in arrays.items():
        if key=='states':result[key]=value[[0]+[i+1 for i in keep]].copy()
        elif key=='sample_uv':result[key]=value.copy()
        else:
            if len(value)!=len(operations):raise ValueError(f'Unknown task array layout: {key}')
            result[key]=value[keep].copy()
    meta=copy.deepcopy(metadata)
    meta['operations']=[meta['operations'][i] for i in keep]
    previous=metadata.get('execution_simplification',{})
    source=previous.get('source_operation_indices',list(range(len(operations))))
    omitted=previous.get('omitted_source_operations',[])+source[index:index+count]
    meta['execution_simplification']=dict(source_operation_indices=[source[i] for i in keep],
        omitted_source_operations=sorted(omitted),
        reference_return_error_m=max(error,previous.get('reference_return_error_m',0.)),
        reason='User-authorized omission of redundant precrease pair on already scored mesh',
        physical_steps_fabricated=False)
    return result,meta
