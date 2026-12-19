"""Preserve useful offline skill candidates independently of total fit loss.

Candidate checkpoints are not accepted physical models or new training branches.
"""
import copy
import math


def guard_review_decision(decision, record):
    """Pause for diagnosis if a fixed, previously passed skill regresses."""
    if decision=='nonfinite_review':
        return decision
    if record.get('onset_regression',{}).get('passed') is False:
        return 'offline_skill_regression_review_required'
    return decision


def select_skill_candidates(record,previous=None):
    state=copy.deepcopy(previous or {});changed=[]
    guard=record.get('onset_regression',{})
    if not guard.get('passed'):return state,changed
    for split in ('train','valid'):
        check=guard.get('checks',{}).get(split,{})
        if (not check.get('passed') or not check.get('expected_grasp_hands') or
                check.get('actual_closed')!=check['expected_grasp_hands'] or
                not check.get('expected_hands') or check.get('actual_open')!=check['expected_hands']):
            return state,changed
    wrist=record['forecast']['valid']['overall']['executed_wrist_position_cm']['mean']
    if not math.isfinite(wrist):return state,changed
    snapshot=dict(step=record['step'],valid_wrist_cm=wrist,all_grasp_and_release_endpoints_preserved=True,
        interpretation='Offline candidate only; no physical or unseen-task success claim.')
    old=state.get('best_skill_wrist')
    if old is None or wrist<old['valid_wrist_cm']:
        state['best_skill_wrist']=dict(snapshot,checkpoint='best_skill_wrist.pt');changed.append('best_skill_wrist')
    ratios={}
    for split in ('train','valid'):
        counts=record['joint_motion_onsets']['splits'][split]['first_release_per_operation']['transitions']['overall']
        total=counts.get('observed_release_initial_motion_targets',0)
        if not total:return state,changed
        ratios[split]=counts['observed_release_initial_motion_hits']/total
    minimum=min(ratios.values());old=state.get('best_release_initiation')
    if (old is None or minimum>old['minimum_initial_motion_recall'] or
            (minimum==old['minimum_initial_motion_recall'] and wrist<old['valid_wrist_cm'])):
        state['best_release_initiation']=dict(snapshot,checkpoint='best_release_initiation.pt',
            initial_motion_recall=ratios,minimum_initial_motion_recall=minimum)
        changed.append('best_release_initiation')
    return state,changed
