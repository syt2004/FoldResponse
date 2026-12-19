"""Preserve goal-dependent assistance across native diagnostic checkpoints."""
import copy
import numpy as np


def snapshot_runtime(assist):
    if assist is None:
        return None
    return dict(version='grasp_runtime_v1', operation=assist.operation,
                capture_allowed=None if assist.capture_allowed is None else assist.capture_allowed.tolist(),
                panel_carry_allowed=None if assist.panel_carry_allowed is None else assist.panel_carry_allowed.tolist())


def restore_runtime(assist, runtime, config, count):
    if runtime is None:
        if config.get('fold_panel_carry'):
            raise ValueError('Active panel checkpoint needs recorded assistance runtime')
        return
    if runtime.get('version') != 'grasp_runtime_v1' or runtime.get('operation') not in (None,'fold','unfold','flip'):
        raise ValueError('Unknown checkpoint assistance runtime')
    masks={}
    for key in ('capture_allowed','panel_carry_allowed'):
        value=runtime.get(key)
        mask=None if value is None else np.asarray(value)
        if mask is not None and (mask.dtype != np.bool_ or mask.shape != (count,)):
            raise ValueError('Checkpoint assistance mask differs from physical mesh')
        masks[key]=None if mask is None else mask.copy()
    panel=config.get('fold_panel_carry')
    if panel:
        if (panel.get('version') not in ('observed_moving_panel_two_wrist_carry_v1','observed_moving_panel_single_hand_carry_v1')
                or runtime['operation'] not in ('fold','unfold') or masks['panel_carry_allowed'] is None):
            raise ValueError('Unknown or incomplete checkpoint panel assistance')
        assist.config['fold_panel_carry']=copy.deepcopy(panel)
    assist.operation=runtime['operation']
    for key,value in masks.items():
        setattr(assist,key,value)


def reconstruct_policy_runtime(directory, metadata, rest):
    """Explicit migration for old held policy snapshots using recorded masks.

    No current geometry, target shape or controller is inferred. The capture
    mask is decoded from the saved goal; the active panel mask is its saved
    physical vertex IDs. Reject missing evidence instead of using defaults.
    """
    index=metadata.get('rollout_state',{}).get('operation')
    if type(index) is not int:
        raise ValueError('Legacy reconstruction needs a recorded policy operation')
    path=directory.parent/f'operation_{index:02d}_initial_observation.npz'
    with np.load(path) as data:
        uv=data['material_uv'].reshape(-1,2)
        goal=data['goal']
    count=len(uv)
    if goal.shape != (8+6*count,) or not np.isfinite(goal).all() or not np.array_equal(goal[:3],np.eye(3)[goal[:3].argmax()]):
        raise ValueError('Invalid recorded policy goal')
    moving=goal[8:8+count]
    if not np.isin(moving,[0,1]).all():
        raise ValueError('Invalid recorded moving-material mask')
    nearest=np.linalg.norm(rest[:,None,[0,2]]-uv[None],axis=2).argmin(axis=1)
    capture=moving[nearest].astype(bool) if metadata['args'].get('assist_material_selection') else None
    states=metadata['grasp_assist_state']
    saved=[v['fold_panel_carry_state'] for v in states.values() if 'fold_panel_carry_state' in v]
    if len(saved)!=1:
        raise ValueError('Legacy reconstruction needs one recorded active panel')
    ids=np.asarray(saved[0]['ids'])
    if ids.dtype.kind not in 'iu' or not len(ids) or np.any(ids<0) or np.any(ids>=len(rest)) or len(np.unique(ids))!=len(ids):
        raise ValueError('Invalid saved panel material IDs')
    panel=np.zeros(len(rest),bool);panel[ids]=True
    cfg=metadata['grasp_assist_config']['fold_panel_carry']
    if cfg.get('selection')!='explicit_global_reference_soft_scaffold_v1' or not panel.all():
        raise ValueError('Only fully evidenced global-panel legacy snapshots can be reconstructed')
    return dict(version='grasp_runtime_v1',operation=('fold','unfold','flip')[goal[:3].argmax()],
                capture_allowed=None if capture is None else capture.tolist(),panel_carry_allowed=panel.tolist())
