"""Fresh closed-loop physics for any registered work using one shared policy.

No demonstrated robot trajectories, teacher timestamps or task-specific controllers
are loaded. Optional common contact correction is explicitly labelled hybrid
execution. Successful geometry is a review candidate, not automatic visual
acceptance. Failed attempts retain their real trajectories and diagnostics.
"""
import argparse
import atexit
from collections import deque
import copy
import hashlib
import json
import os
import pickle
from pathlib import Path
import select
import signal
import struct
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fold_env.interactive import HandPaperEnv
from fold_env.learning_env import LearningEnv
from fold_env.origami_task import OrigamiTask
from fold_env.multitask_data import augment_observation
from fold_env.training_phase import RunActivityLock, require_latest_checkpoint
from fold_env.policy_scene import PolicyAssistance
def create_scene(*args, **kwargs):
    from scripts.validate_uipc_hand_joints import main
    return main(*args, **kwargs)


class ActorProcess:
    def __init__(self,checkpoint,out,seed,device,return_command=False,trace_plans=None,held_execution=None,free_execution=None,
                 joint_velocity_observation=None,joint_speed_limit_rad_s=None,initial_rng_state=None,release_execution=None,
                 regression_runtime=None,command_timing=None,execution_dt=None):
        self.log=(out/'actor.log').open('w')
        self.process=subprocess.Popen([str(ROOT/'.venv-learn/bin/python'),str(ROOT/'scripts/shared_diffusion_worker.py'),
            str(checkpoint),'--seed',str(seed),'--device',device,*(['--return-command'] if return_command else []),
            *(['--trace-plans',str(trace_plans)] if trace_plans else []),
            *(['--held-execution',json.dumps(held_execution)] if held_execution else []),
            *(['--free-execution',json.dumps(free_execution)] if free_execution else []),
            *(['--release-execution',json.dumps(release_execution)] if release_execution else []),
            *(['--regression-runtime',str(regression_runtime)] if regression_runtime else []),
            *(['--command-timing',json.dumps(command_timing)] if command_timing else []),
            *(['--execution-dt',str(execution_dt)] if execution_dt is not None else []),
            *(['--joint-speed-limit-rad-s',str(joint_speed_limit_rad_s)] if joint_speed_limit_rad_s is not None else []),
            *(['--initial-rng-state',str(initial_rng_state)] if initial_rng_state is not None else []),
            *(['--joint-velocity-observation',joint_velocity_observation] if joint_velocity_observation else [])],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,
            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    def call(self,value):
        payload=pickle.dumps(value,protocol=4)
        self.process.stdin.write(struct.pack('<Q',len(payload))+payload);self.process.stdin.flush()
        if not select.select([self.process.stdout],[],[],120)[0]:raise RuntimeError('Actor timed out')
        header=self.process.stdout.read(8)
        if len(header)!=8:raise RuntimeError('Actor exited: inspect actor.log')
        size=struct.unpack('<Q',header)[0]
        if size>1000000:raise RuntimeError('Actor protocol corrupted')
        return pickle.loads(self.process.stdout.read(size))
    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=10)
        self.log.close()


def validate_handoff_resume(path, work, source, dataset_sha256, config, operation_count,
                            allow_hinge_projection=False, allow_per_joint_release=False,
                            allow_release_retreat=False, allow_release_horizon=False,
                            allow_near_goal_hinge_release=False, allow_hand_separation=False,
                            allow_proxy_acceptance=False, allow_twist_projection=False,
                            allow_free_execution=False, allow_held_execution=False,
                            allow_stalled_reach=False,allow_captured_velocity_mask=False,
                            allow_wrist_solver_backoff=False,allow_joint_speed_limit=False,allow_flip_projection=False,allow_flip_chunk=False,
                            allow_release_tolerance_alignment=False, allow_released_unfold=False,
                            allow_contact_aware_drag=False, allow_held_release=False,
                            allow_observed_release=False,allow_terminal_feedback=False,allow_intermediate_motion=False,
                            allow_flip_release=False,allow_intermediate_unfold_release=False,allow_capture_alignment=False,
                            allow_pre_capture_hold=False, allow_release_tracking=False,
                            allow_aligned_fold_hold=False, allow_release_continuity=False,
                            allow_closed_pad_target=False,allow_capture_drag_transition=False):
    """A suffix probe must retain the recorded scene and never become a fresh trial."""
    path=Path(path)
    if not (path/'save_state_verification.json').exists():
        raise ValueError('Handoff save was not verified')
    metadata=json.loads((path/'learning_checkpoint.json').read_text())
    state=metadata['rollout_state']
    index=state.get('next_operation')
    if state.get('work')!=work or state.get('dataset_sha256')!=dataset_sha256:
        raise ValueError('Handoff work or dataset differs')
    if Path(state['source_environment']).resolve()!=source.resolve():
        raise ValueError('Handoff source environment differs')
    if type(index) is not int or not 0<index<operation_count:
        raise ValueError('Handoff must start at a recorded nonterminal operation boundary')
    execution=json.loads(Path(state['execution']).read_text())
    for key in ('hand_paper_friction_override','hand_paper_normal_resistance_override','solver_velocity_tolerance_override','fold_assistance_profile','capture_observation',
                'open_hand_clearance','adaptive_release_execution','held_wrist_hinge_projection',
                'release_contact_retreat','near_goal_hinge_release','open_hand_separation',
                'hand_proxy_affine_acceptance_limit','adaptive_held_execution','adaptive_free_execution','bimanual_fold_assistance',
                'joint_velocity_observation','wrist_solver_backoff','joint_speed_limit_rad_s','flip_wrist_projection','flip_chunk_execution',
                'bimanual_fold_chunk_execution','held_goal_replanning','released_unfold_completion',
                'paper_drag_mode_override','grasp_release_observation','terminal_fold_feedback','intermediate_handoff_motion',
                'flip_release_execution','intermediate_unfold_release','leading_precrease_compilation','grasp_capture_alignment',
                'command_timing','release_finger_tracking','grip_release_strength_continuity','release_contact_finger_pause',
                'capture_drag_transition'):
        if execution.get(key)!=config.get(key):
            if key=='capture_drag_transition' and allow_capture_drag_transition and execution.get(key) is None:
                from fold_env.paper_drag import CAPTURE_DRAG_TRANSITIONS
                if config.get(key) in CAPTURE_DRAG_TRANSITIONS:continue
            if allow_release_continuity and execution.get(key) is None:
                from fold_env.release_continuity import GRIP_STRENGTH_CONTINUITY_V1,RELEASE_CONTACT_PAUSE_V1
                allowed={'grip_release_strength_continuity':GRIP_STRENGTH_CONTINUITY_V1,
                         'release_contact_finger_pause':RELEASE_CONTACT_PAUSE_V1}
                if key in allowed and config.get(key)==allowed[key]:continue
            if key=='release_finger_tracking' and allow_release_tracking:
                from fold_env.policy_release_tracking import RELEASE_TRACKING_CONFIGS, RELEASE_TRACKING_V1, RELEASE_TRACKING_V2
                if ((execution.get(key) is None and config.get(key) in RELEASE_TRACKING_CONFIGS) or
                        (execution.get(key)==RELEASE_TRACKING_V1 and config.get(key)==RELEASE_TRACKING_V2)):
                    continue
            if key=='grasp_capture_alignment' and allow_capture_alignment and execution.get(key) is None:
                from fold_env.grasp_assist import OBSERVED_CAPTURE_ALIGNMENT_V1
                if config.get(key)==OBSERVED_CAPTURE_ALIGNMENT_V1:continue
            if key=='intermediate_unfold_release' and allow_intermediate_unfold_release and execution.get(key) is None:
                from fold_env.practical_unfold import CAPTURED_UNFOLD_V1
                if config.get(key)==CAPTURED_UNFOLD_V1:continue
            if key=='flip_release_execution' and allow_flip_release and execution.get(key) is None:
                from fold_env.held_chunk_execution import FLIP_RELEASE_EXECUTION_V1
                if config.get(key)==FLIP_RELEASE_EXECUTION_V1:continue
            if key=='intermediate_handoff_motion' and allow_intermediate_motion and execution.get(key) is None:
                from fold_env.policy_handoff import INTERMEDIATE_FREE_MOTION_V1
                if config.get(key)==INTERMEDIATE_FREE_MOTION_V1:continue
            if key=='terminal_fold_feedback' and allow_terminal_feedback and execution.get(key) is None:
                from fold_env.policy_fold_feedback import TERMINAL_FOLD_FEEDBACK_CONFIGS
                if config.get(key) in TERMINAL_FOLD_FEEDBACK_CONFIGS:continue
            if key=='grasp_release_observation' and allow_observed_release and execution.get(key) is None:
                from fold_env.grasp_assist import OBSERVED_RELEASE_V1
                if config.get(key)==OBSERVED_RELEASE_V1:continue
            if (key=='adaptive_held_execution' and allow_held_release and
                    execution.get(key)==dict(max_execute_steps=32,maximum_joint_change_degrees=8) and
                    config.get(key)==dict(max_execute_steps=32,maximum_joint_change_degrees=8,
                                          predicted_release_steps=64)):
                continue
            if key=='paper_drag_mode_override' and allow_contact_aware_drag and execution.get(key) is None:
                from fold_env.paper_drag import RELEASE_DRAG_MODES
                if (config.get(key) in RELEASE_DRAG_MODES and
                        execution.get('actual_scene_args',{}).get('paper_drag_mode')=='unheld_only'):
                    continue
            if key=='released_unfold_completion' and allow_released_unfold and execution.get(key) is None:
                from fold_env.practical_unfold import RELEASED_UNFOLD_V1
                if config.get(key)==RELEASED_UNFOLD_V1:continue
            if (key=='adaptive_release_execution' and allow_release_tolerance_alignment and
                    isinstance(execution.get(key),dict) and execution[key].get('goal_tolerance_m')==.05 and
                    config.get(key)==dict(execution[key],goal_tolerance_m=.06)):
                continue  # Align learned-chunk eligibility with the existing geometric candidate gate only.
            if key=='flip_chunk_execution' and allow_flip_chunk and execution.get(key) is None:
                from fold_env.held_chunk_execution import FLIP_CHUNK_EXECUTION_V1
                if config.get(key)==FLIP_CHUNK_EXECUTION_V1:continue
            if key=='flip_wrist_projection' and allow_flip_projection and execution.get(key) is None:
                from fold_env.policy_flip_projection import FLIP_WRIST_PROJECTION_V1
                if config.get(key)==FLIP_WRIST_PROJECTION_V1:continue
            if (key=='joint_speed_limit_rad_s' and allow_joint_speed_limit and
                    execution.get(key) is None and config.get(key)==3.):continue
            if key=='wrist_solver_backoff' and allow_wrist_solver_backoff:
                from fold_env.policy_wrist_backoff import WRIST_SOLVER_BACKOFF_CONFIGS,WRIST_SOLVER_BACKOFF_V1,WRIST_SOLVER_BACKOFF_V2
                if (execution.get(key) is None and config.get(key) in WRIST_SOLVER_BACKOFF_CONFIGS or
                        execution.get(key)==WRIST_SOLVER_BACKOFF_V1 and config.get(key)==WRIST_SOLVER_BACKOFF_V2):continue
            if (key=='joint_velocity_observation' and allow_captured_velocity_mask
                    and execution.get(key) is None and config.get(key)=='captured_zero'):
                continue  # Observation modality only; native state and learned parameters are unchanged.
            if (key=='adaptive_held_execution' and allow_held_execution and execution.get(key) is None
                    and config.get(key)==dict(max_execute_steps=32,maximum_joint_change_degrees=8)):
                continue
            if (key=='adaptive_free_execution' and allow_free_execution and execution.get(key) is None
                    and config.get(key)==dict(max_execute_steps=32,open_palm_degrees=5)):
                continue  # Runtime sequence length only; preserve the native state and predicted commands.
            if (key=='held_wrist_hinge_projection' and allow_twist_projection and
                    execution.get(key)=={'version':'observed_crease_arc_v1'}):
                from fold_env.policy_hinge_projection import TWIST_PROJECTION_V2
                if config.get(key)==TWIST_PROJECTION_V2:continue
            if (key=='hand_proxy_affine_acceptance_limit' and allow_proxy_acceptance and
                    execution.get(key) is None and config.get(key)==.05):
                continue  # Future observation check only; native constitutions unchanged.
            if key=='open_hand_separation' and allow_hand_separation and execution.get(key) is None:
                from fold_env.policy_hand_separation import OPEN_HAND_SEPARATION_V1
                if config.get(key)==OPEN_HAND_SEPARATION_V1:continue
            if (key=='near_goal_hinge_release' and allow_near_goal_hinge_release and execution.get(key) is None
                    and execution.get('held_wrist_hinge_projection')=={'version':'observed_crease_arc_v1'}):
                from fold_env.policy_hinge_projection import NEAR_GOAL_RELEASE_V1
                if config.get(key)==NEAR_GOAL_RELEASE_V1:
                    continue
            if (key=='adaptive_release_execution' and allow_release_horizon and
                    isinstance(execution.get(key),dict)):
                prior=execution[key].get('max_execute_steps')
                if (type(prior) is int and 0<prior<64 and
                        config.get(key)==dict(execution[key],max_execute_steps=2*prior) and
                        2*prior<=min(64,config.get('prediction_steps',0))):
                    continue  # only a longer already-learned future command sequence
            if key=='release_contact_retreat' and allow_release_retreat and execution.get(key) is None:
                from fold_env.policy_release_retreat import RELEASE_RETREAT_V1
                if config.get(key)==RELEASE_RETREAT_V1:
                    continue  # explicit future wrist-velocity guard, same native state/physics
            if (key=='held_wrist_hinge_projection' and allow_hinge_projection and
                    execution.get(key) is None and
                    config.get(key)=={'version':'observed_crease_arc_v1'}):
                continue  # explicit diagnostic change to future actions only
            if (key=='adaptive_release_execution' and allow_per_joint_release and
                    isinstance(execution.get(key),dict) and
                    execution[key].get('opening_evidence','maximum_joint')=='maximum_joint' and
                    config.get(key)==dict(execution[key],opening_evidence='per_joint')):
                continue  # same physical gate/horizon, only learned intent recognition
            raise ValueError(f'Handoff execution contract differs: {key}')
    prior_contact=(execution.get('contact_controller') or {}).get('config')
    if prior_contact!=config.get('contact_correction'):
        from fold_env.policy_contact_control import STALLED_REACH_V1, STALLED_REACH_V2
        expected=[dict(prior_contact or {},stalled_reach=value) for value in (STALLED_REACH_V1,STALLED_REACH_V2)]
        from fold_env.policy_contact_control import PRE_CAPTURE_HOLD_V1
        hold_change=(allow_pre_capture_hold and prior_contact and
                     config.get('contact_correction')==dict(prior_contact,pre_capture_wrist_hold=PRE_CAPTURE_HOLD_V1))
        from fold_env.policy_contact_control import CLOSED_PAD_TARGET_V1
        closed_pad_change=(allow_closed_pad_target and prior_contact and
            config.get('contact_correction')==dict(prior_contact,closed_pad_target=CLOSED_PAD_TARGET_V1))
        aligned_hold_change=(allow_aligned_fold_hold and prior_contact and
            config.get('adaptive_release_execution',{}).get('goal_tolerance_m') in (.05,.06) and
            config.get('contact_correction')==dict(prior_contact,folded_wrist_hold_m=.05))
        if not (closed_pad_change or hold_change or aligned_hold_change or (allow_stalled_reach and prior_contact and config.get('contact_correction') in expected)):
            raise ValueError('Handoff contact controller differs')
    for key,value in config.get('handoff_contract',{}).items():
        if execution.get('handoff_contract',{}).get(key)!=value:
            raise ValueError(f'Handoff acceptance contract differs: {key}')
    return index,metadata,execution


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diagnostic-closed-pad-target',action='store_true',
                   help='Native suffix test of bounded observed-wrist closed-pad contact correction')
    p.add_argument('--diagnostic-capture-drag-transition',action='store_true',
                   help='Native suffix test of a passive drag fade after observed capture')
    p.add_argument('--save-diagnostic-checkpoint-steps',type=int,nargs='+',default=[],
                   help='Save specified accepted physics steps for local diagnosis; not actor continuation')
    p.add_argument('--save-diagnostic-stall-checkpoints','--save-stall-checkpoints',action='store_true',
                   help='Save at most3accepted difficult-solve states, including in a fresh full rollout; no actor continuation')
    p.add_argument('--config',default='configs/shared_diffusion_v1.json')
    p.add_argument('--policy',required=True);p.add_argument('--work',required=True)
    p.add_argument('--output',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--condition',choices=['nominal','perturbed'],default='nominal')
    p.add_argument('--regression-case',type=Path)
    p.add_argument('--regression-case-sha256')
    p.add_argument('--regression-profile',choices=['frozen','candidate'])
    p.add_argument('--diagnostic-capture-alignment',action='store_true',
                   help='Require observed pad opposition before acquiring new local grasp attachments')
    p.add_argument('--diagnostic-intermediate-unfold-release',action='store_true',
                   help='Align captured intermediate unfold release with its declared practical handoff tolerance')
    p.add_argument('--diagnostic-intermediate-motion',action='store_true',
                   help='Permit intermediate handoff with fully released open moving hands; keep final wrist gate')
    p.add_argument('--diagnostic-flip-release',action='store_true',
                   help='Permit the same observed-stability learned-release execution for completed rigid flips')
    p.add_argument('--max-steps',type=int,default=140000)
    p.add_argument('--max-operation-steps',type=int,default=14000)
    p.add_argument('--wall-seconds',type=float,default=14400)
    p.add_argument('--actor-device',default='cuda:0')
    p.add_argument('--trace-actor-plans',action='store_true',help='Save the latest exact inference history and predicted chunk for diagnosis')
    p.add_argument('--diagnostic-captured-velocity-mask',action='store_true',
                   help='Permit only the captured-hand velocity observation mask in a handoff comparison')
    p.add_argument('--diagnostic-wrist-solver-backoff',action='store_true',
                   help='Permit only wrist-rate backoff from previous valid solver iterations in a handoff comparison')
    p.add_argument('--diagnostic-flip-chunk',action='store_true',
                   help='Permit guarded learned chunks for dual-captured rigid flips in a suffix diagnostic')
    p.add_argument('--diagnostic-flip-projection',action='store_true',
                   help='Permit only a common captured-wrist rigid motion during flips in a suffix diagnostic')
    p.add_argument('--diagnostic-steps',type=int,default=0,help='Infrastructure smoke only, never full success')
    p.add_argument('--diagnostic-policy-ablation',choices=('hold_current','hold_after_capture'),
                   help='Diagnostic only: suppress learned actions and targets before all assistance')
    p.add_argument('--diagnostic-policy-ablation-operation',type=int,default=0,
                   help='First operation eligible for a bounded policy ablation')
    p.add_argument('--save-handoffs',action='store_true',help='Save native released-boundary states for separate continuation diagnostics')
    p.add_argument('--save-goal-entries',action='store_true',
                   help='Save native held states on first goal entry for separate physics diagnostics; not released handoffs')
    p.add_argument('--resume-handoff',type=Path,
                   help='Diagnostic only: restore a released native boundary; requires --diagnostic-steps')
    p.add_argument('--resume-demonstration-boundary',type=Path,
                   help='Diagnostic only: policy takes over a native demonstration boundary; no teacher suffix')
    p.add_argument('--resume-actor-rng',type=Path,
                   help='Explicit verified RNG artifact for that native goal-reset boundary')
    p.add_argument('--diagnostic-add-hinge-projection',action='store_true',
                   help='Permit only the declared wrist arc controller to be added after a native diagnostic restore')
    p.add_argument('--diagnostic-per-joint-release',action='store_true',
                   help='Permit only maximum-angle to per-joint learned-opening recognition in a suffix diagnostic')
    p.add_argument('--diagnostic-add-release-retreat',action='store_true',
                   help='Permit only the declared released-contact wrist guard after a native diagnostic restore')
    p.add_argument('--diagnostic-release-tracking',action='store_true',
                   help='Permit bounded measured finger tracking during learned release after native restore')
    p.add_argument('--diagnostic-release-continuity',action='store_true',
                   help='Enable verified release-strength continuity and contact finger pause after native restore')
    p.add_argument('--diagnostic-aligned-fold-hold',action='store_true',
                   help='Align captured wrist holding with the existing5cm release entry tolerance')
    p.add_argument('--diagnostic-extend-release-horizon',action='store_true',
                   help='Permit only a doubling of the learned release horizon in a suffix diagnostic')
    p.add_argument('--diagnostic-align-release-tolerance',action='store_true',
                   help='Permit only5cm->6cm release-chunk eligibility; preserve physical and completion checks')
    p.add_argument('--diagnostic-released-unfold',action='store_true',
                   help='Permit the declared detached intermediate-unfold handoff in a native suffix diagnostic')
    p.add_argument('--diagnostic-contact-aware-drag',action='store_true',
                   help='Compare a declared passive damping transition after native handoff restore')
    p.add_argument('--diagnostic-held-release',action='store_true',
                   help='Follow an existing captured64-step forecast when it predicts full release')
    p.add_argument('--diagnostic-observed-release',action='store_true',
                   help='Require both commanded and actual pad opening before removing grasp attachment')
    p.add_argument('--diagnostic-terminal-feedback',action='store_true',
                   help='Add declared measured terminal wrist-angle feedback at a native boundary')
    p.add_argument('--diagnostic-near-goal-hinge-release',action='store_true',
                   help='Permit the measured-completion hinge exit in a native suffix diagnostic')
    p.add_argument('--diagnostic-add-hand-separation',action='store_true',
                   help='Permit measured free-open hand wrist separation in a native suffix diagnostic')
    p.add_argument('--diagnostic-proxy-acceptance',action='store_true',
                   help='Permit5percent only for declared meshless proxies, retain2percent surface check')
    p.add_argument('--diagnostic-twist-projection',action='store_true',
                   help='Project learned translation and rotation together at a native diagnostic boundary')
    p.add_argument('--diagnostic-free-execution',action='store_true',
                   help='Permit only guarded32-step open-hand learned execution at a native diagnostic boundary')
    p.add_argument('--diagnostic-held-execution',action='store_true',
                   help='Permit only guarded32-step captured-hand learned execution at a native diagnostic boundary')
    p.add_argument('--diagnostic-newton-iterations',type=int,
                   help='Increase only the Newton work budget after native restore; tolerances and mechanics unchanged')
    p.add_argument('--diagnostic-affine-rate-tol',type=float,
                   help='Native suffix diagnostic only: affine Newton increment tolerance, at most .2; contacts and state checks unchanged')
    p.add_argument('--diagnostic-paper-assist-stiffness',type=float,
                   help='Native suffix diagnostic only: compliant paper attachment/fixture stiffness in N/m, within1000..5000; no contact removal')
    p.add_argument('--diagnostic-stalled-reach',action='store_true',
                   help='Permit only observed closed-hand stalled-reach recovery in a native suffix diagnostic')
    p.add_argument('--diagnostic-pre-capture-hold',action='store_true',
                   help='Permit one bounded near-material wrist pause in a native suffix diagnostic')
    p.add_argument('--diagnostic-joint-speed-limit',action='store_true',
                   help='Permit only3rad/s finger decoding in an isolated native suffix diagnostic')
    p.add_argument('--solver-trace-window',type=int,nargs=2,metavar=('START','END'),
                   help='Diagnostic only: log native Newton residuals in this local step interval; physics unchanged')
    a=p.parse_args();config=json.loads((ROOT/a.config).read_text())
    demo_handoff_tolerance=float(config.get('demo_handoff_geometry_tolerance_m',.08))
    if not np.isfinite(demo_handoff_tolerance) or not 0<demo_handoff_tolerance<=.1:
        p.error('Simplified visual handoff tolerance must be finite and within (0, .1]m')
    demo_unfold_tolerance=float(config.get('demo_intermediate_unfold_geometry_tolerance_m',demo_handoff_tolerance))
    if not np.isfinite(demo_unfold_tolerance) or not demo_handoff_tolerance<=demo_unfold_tolerance<=.1:
        p.error('Intermediate unfold tolerance must be finite, at least the common tolerance, and at most .1m')
    if (any(key in config for key in ('demo_handoff_geometry_tolerance_m',
                                     'demo_intermediate_unfold_geometry_tolerance_m')) and
            config.get('simulation_mode')!='kinematic_assisted_demo_v1'):
        p.error('Visual handoff tolerance is only configurable for simplified demos')
    if a.diagnostic_policy_ablation and (a.diagnostic_steps<=0 or
            config.get('simulation_mode')!='kinematic_assisted_demo_v1' or a.resume_handoff):
        p.error('Policy ablation requires a bounded fresh simplified diagnostic')
    if a.diagnostic_policy_ablation_operation<0 or (a.diagnostic_policy_ablation_operation and not a.diagnostic_policy_ablation):
        p.error('Ablation operation requires a policy ablation and a nonnegative index')
    if a.save_diagnostic_checkpoint_steps and (not a.diagnostic_steps or
            any(s<=0 or s>a.diagnostic_steps for s in a.save_diagnostic_checkpoint_steps)):
        p.error('Explicit diagnostic snapshots require valid positive diagnostic steps')
    # Saving a valid native state is read-only and must not turn a fresh full
    # evaluation into a suffix/short diagnostic. Keep the existing3snapshot cap
    # and require finite execution bounds instead of a diagnostic stopping point.
    if a.save_diagnostic_stall_checkpoints and not (
            a.max_steps>0 and np.isfinite(a.wall_seconds) and a.wall_seconds>0):
        p.error('Difficult-solve snapshots require positive finite execution bounds')
    from fold_env.paper_drag import CAPTURE_DRAG_TRANSITIONS
    if config.get('capture_drag_transition') not in (None,*CAPTURE_DRAG_TRANSITIONS):
        p.error('Unknown capture-drag transition')
    if a.diagnostic_capture_drag_transition and (not a.resume_handoff or not config.get('capture_drag_transition')):
        p.error('Capture drag diagnostic requires a native handoff and explicit common profile')
    if a.diagnostic_closed_pad_target and (not a.resume_handoff or
            not config.get('contact_correction',{}).get('closed_pad_target')):
        p.error('Closed-pad target diagnostic requires a native handoff and explicit common profile')
    from fold_env.release_continuity import GRIP_STRENGTH_CONTINUITY_V1,RELEASE_CONTACT_PAUSE_V1
    if config.get('grip_release_strength_continuity') not in (None,GRIP_STRENGTH_CONTINUITY_V1):
        p.error('Unknown grip release strength continuity')
    if config.get('release_contact_finger_pause') not in (None,RELEASE_CONTACT_PAUSE_V1):
        p.error('Unknown released-contact finger pause')
    if a.diagnostic_release_continuity and (not a.resume_handoff or
            config.get('grip_release_strength_continuity')!=GRIP_STRENGTH_CONTINUITY_V1 or
            config.get('release_contact_finger_pause')!=RELEASE_CONTACT_PAUSE_V1):
        p.error('Release continuity diagnostic requires a native handoff and both declared guards')
    from fold_env.omit_precrease import LEADING_SCORED_PRECREASE_V1
    if config.get('leading_precrease_compilation') not in (None,LEADING_SCORED_PRECREASE_V1):
        p.error('Unknown leading precrease compilation profile')
    if a.diagnostic_align_release_tolerance and (not a.resume_handoff or a.diagnostic_steps<=0 or
            config.get('adaptive_release_execution',{}).get('goal_tolerance_m')!=.06):
        p.error('Release tolerance diagnostic requires a bounded handoff and6cm release eligibility')
    # Standalone suffix diagnostics must also prevent a training restart.
    policy_path = (ROOT / a.policy).resolve()
    activity_lock = RunActivityLock(policy_path.parent)
    atexit.register(activity_lock.close)
    policy_digest=require_latest_checkpoint(policy_path.parent, policy_path)
    from fold_env.held_chunk_execution import FLIP_RELEASE_EXECUTION_V1,release_operation_eligible
    if config.get('flip_release_execution') not in (None,FLIP_RELEASE_EXECUTION_V1):
        p.error('Unknown flip release execution')
    if config.get('flip_release_execution') and not config.get('adaptive_release_execution'):
        p.error('Flip release requires the existing learned-release detector and stability gates')
    if a.diagnostic_flip_release and (not a.resume_handoff or config.get('flip_release_execution')!=FLIP_RELEASE_EXECUTION_V1):
        p.error('Flip release suffix comparison requires native handoff and explicit profile')
    from fold_env.policy_handoff import INTERMEDIATE_FREE_MOTION_V1,observed_handoff_ready
    if config.get('intermediate_handoff_motion') not in (None,INTERMEDIATE_FREE_MOTION_V1):
        p.error('Unknown intermediate motion handoff profile')
    if a.diagnostic_intermediate_motion and (not a.resume_handoff or config.get('intermediate_handoff_motion')!=INTERMEDIATE_FREE_MOTION_V1):
        p.error('Intermediate motion comparison requires a native handoff and explicit profile')
    if config.get('terminal_fold_feedback') is not None:
        from fold_env.policy_fold_feedback import TERMINAL_FOLD_FEEDBACK_CONFIGS
        if (config['terminal_fold_feedback'] not in TERMINAL_FOLD_FEEDBACK_CONFIGS or
                not config.get('held_wrist_hinge_projection')):
            p.error('Terminal feedback requires declared hinge projection and shared parameters')
    from fold_env.practical_unfold import CAPTURED_UNFOLD_V1,intermediate_unfold_tolerance,intermediate_unfold_release_ready
    if config.get('intermediate_unfold_release') is not None:
        from fold_env.policy_fold_feedback import TERMINAL_FOLD_FEEDBACK_V2
        from fold_env.practical_unfold import RELEASED_UNFOLD_V1
        if (config['intermediate_unfold_release']!=CAPTURED_UNFOLD_V1 or
                config.get('released_unfold_completion')!=RELEASED_UNFOLD_V1 or
                config.get('terminal_fold_feedback')!=TERMINAL_FOLD_FEEDBACK_V2):
            p.error('Intermediate unfold release requires the explicit practical handoff and terminal servo')
    if a.diagnostic_intermediate_unfold_release and (not a.resume_handoff or not config.get('intermediate_unfold_release')):
        p.error('Intermediate unfold release comparison requires a native handoff and explicit profile')
    if a.diagnostic_terminal_feedback and (not a.resume_handoff or not config.get('terminal_fold_feedback')):
        p.error('Terminal feedback diagnostic requires a native handoff and explicit configuration')
    if config.get('grasp_release_observation') is not None:
        from fold_env.grasp_assist import OBSERVED_RELEASE_V1
        if config['grasp_release_observation']!=OBSERVED_RELEASE_V1:
            p.error('Unknown observed release contract')
    from fold_env.grasp_assist import OBSERVED_CAPTURE_ALIGNMENT_V1
    if config.get('grasp_capture_alignment') not in (None,OBSERVED_CAPTURE_ALIGNMENT_V1):
        p.error('Unknown actual grasp capture alignment')
    if a.diagnostic_capture_alignment and (not a.resume_handoff or not config.get('grasp_capture_alignment')):
        p.error('Capture alignment comparison requires a native handoff and explicit profile')
    if a.diagnostic_observed_release and (not a.resume_handoff or not config.get('grasp_release_observation')):
        p.error('Observed release diagnostic requires native handoff and explicit configuration')
    if config.get('paper_drag_mode_override') is not None:
        from fold_env.paper_drag import RELEASE_DRAG_MODES
        if config['paper_drag_mode_override'] not in RELEASE_DRAG_MODES:
            p.error('Unknown passive paper-drag override')
    if a.diagnostic_contact_aware_drag and (not a.resume_handoff or not config.get('paper_drag_mode_override')):
        p.error('Contact-aware drag comparison requires a native handoff and declared override')
    if config.get('released_unfold_completion') is not None:
        from fold_env.practical_unfold import RELEASED_UNFOLD_V1
        if (config['released_unfold_completion']!=RELEASED_UNFOLD_V1 or
                not config.get('adaptive_release_execution')):
            p.error('Released-unfold completion requires the declared contract and learned release execution')
    if a.diagnostic_released_unfold and (not a.resume_handoff or not config.get('released_unfold_completion')):
        p.error('Released-unfold diagnostic requires a native handoff and declared contract')
    if a.resume_actor_rng is not None and (not a.resume_handoff or a.diagnostic_steps<=0):
        p.error('Actor RNG restore requires a bounded native handoff diagnostic')
    if a.diagnostic_stalled_reach and not a.resume_handoff:
        p.error('Stalled-reach diagnostic requires a native handoff restore')
    if a.diagnostic_pre_capture_hold and (not a.resume_handoff or a.diagnostic_steps<=0):
        p.error('Pre-capture hold requires a bounded native handoff diagnostic')
    if config.get('joint_velocity_observation') not in (None,'captured_zero'):
        p.error('Unknown joint-velocity observation mode')
    if a.diagnostic_captured_velocity_mask and (not a.resume_handoff or
            config.get('joint_velocity_observation')!='captured_zero'):
        p.error('Captured-velocity mask diagnostic requires a handoff and declared observation mode')
    if config.get('wrist_solver_backoff') is not None:
        from fold_env.policy_wrist_backoff import WRIST_SOLVER_BACKOFF_CONFIGS
        if config['wrist_solver_backoff'] not in WRIST_SOLVER_BACKOFF_CONFIGS:
            p.error('Unknown wrist solver backoff contract')
    if a.diagnostic_wrist_solver_backoff and (not a.resume_handoff or not config.get('wrist_solver_backoff')):
        p.error('Wrist backoff diagnostic requires a handoff and declared controller')
    if config.get('flip_wrist_projection') is not None:
        from fold_env.policy_flip_projection import FLIP_WRIST_PROJECTION_V1
        if config['flip_wrist_projection']!=FLIP_WRIST_PROJECTION_V1:
            p.error('Unknown flip wrist projection contract')
    if a.diagnostic_flip_projection and (not a.resume_handoff or not config.get('flip_wrist_projection')):
        p.error('Flip projection diagnostic requires a handoff and declared controller')
    if config.get('flip_chunk_execution') is not None:
        from fold_env.held_chunk_execution import FLIP_CHUNK_EXECUTION_V1
        if (config['flip_chunk_execution']!=FLIP_CHUNK_EXECUTION_V1 or
                not config.get('flip_wrist_projection') or not config.get('adaptive_held_execution')):
            p.error('Flip chunks require declared rigid wrist projection and held execution')
    if a.diagnostic_flip_chunk and (not a.resume_handoff or not config.get('flip_chunk_execution')):
        p.error('Flip chunk diagnostic requires a handoff and declared execution scope')
    if config.get('bimanual_fold_chunk_execution') is not None:
        from fold_env.held_chunk_execution import BIMANUAL_FOLD_CHUNK_EXECUTION_V1
        if (config['bimanual_fold_chunk_execution']!=BIMANUAL_FOLD_CHUNK_EXECUTION_V1 or
                not config.get('bimanual_fold_assistance') or not config.get('adaptive_held_execution')):
            p.error('Bimanual fold chunks require observed bimanual crease assistance and held execution')
    if config.get('held_goal_replanning') is not None:
        from fold_env.held_chunk_execution import HELD_GOAL_REPLANNING_V1
        if (config['held_goal_replanning']!=HELD_GOAL_REPLANNING_V1 or
                not config.get('adaptive_held_execution') or not config.get('adaptive_release_execution')):
            p.error('Near-goal replanning requires declared held chunks and existing release tolerance')
    from fold_env.policy_control import with_joint_speed_limit
    effective_limits=with_joint_speed_limit(config.get('deployment_limits'),config.get('joint_speed_limit_rad_s'))
    if a.diagnostic_joint_speed_limit and (not a.resume_handoff or config.get('joint_speed_limit_rad_s')!=3.):
        p.error('Joint-speed diagnostic requires a handoff and explicit3rad/s override')
    if a.solver_trace_window and not (a.diagnostic_steps>0 and 0<=a.solver_trace_window[0]<a.solver_trace_window[1]<=a.diagnostic_steps):
        p.error('Solver trace window must lie inside a positive diagnostic budget')
    if config.get('bimanual_fold_assistance') and (config['bimanual_fold_assistance']!={'version':'observed_bimanual_hinge_v1'}
            or config.get('fold_assistance_profile')!='goal_reference_hinge_v1'
            or config.get('held_wrist_hinge_projection')!={'version':'observed_crease_twist_v2'}
            or config.get('capture_observation')!='assisted_attachment'):
        p.error('Bimanual hinge assistance requires the declared observed-grasp/crease-twist profile')
    if config.get('adaptive_held_execution') and (not config.get('adaptive_release_execution')
            or config.get('action_representation','absolute')!='absolute'
            or not config.get('held_wrist_hinge_projection')):
        p.error('Held execution requires absolute commands, observed release gating and a crease projection')
    if config.get('adaptive_free_execution') and (not config.get('adaptive_release_execution')
            or config.get('action_representation','absolute')!='absolute'
            or not config.get('open_hand_clearance')):
        p.error('Free execution requires absolute commands, release gating and native open-hand clearance')
    if a.diagnostic_free_execution and (not a.resume_handoff or
            config.get('adaptive_free_execution')!=dict(max_execute_steps=32,open_palm_degrees=5)):
        p.error('Diagnostic free execution requires a handoff and the declared32-step open-hand contract')
    if a.diagnostic_held_execution and (not a.resume_handoff or
            config.get('adaptive_held_execution')!=dict(max_execute_steps=32,maximum_joint_change_degrees=8)):
        p.error('Diagnostic held execution requires a handoff and the declared32-step captured-hand contract')
    if a.diagnostic_held_release and (not a.resume_handoff or
            config.get('adaptive_held_execution')!=dict(max_execute_steps=32,maximum_joint_change_degrees=8,
                                                       predicted_release_steps=64)):
        p.error('Held release diagnostic requires a native handoff and declared64-step forecast')
    if a.resume_demonstration_boundary and (a.resume_handoff or a.diagnostic_steps<=0 or
                                           a.condition!='nominal' or a.regression_case or a.resume_actor_rng):
        p.error('Demonstration boundary requires an isolated nominal diagnostic without handoff/RNG/regression overrides')
    if a.resume_handoff and (a.diagnostic_steps<=0 or a.condition!='nominal'):
        p.error('Handoff suffix probes require a positive diagnostic budget and cannot apply a new initial perturbation')
    if a.diagnostic_newton_iterations is not None and not a.resume_handoff:
        p.error('Newton budget diagnostics require a native handoff restore')
    if a.diagnostic_affine_rate_tol is not None and (not a.resume_handoff or
            not np.isfinite(a.diagnostic_affine_rate_tol) or not 0 < a.diagnostic_affine_rate_tol <= .2):
        p.error('Affine tolerance diagnostics require a native handoff and tolerance in (0, .2]')
    if a.diagnostic_paper_assist_stiffness is not None and (not a.resume_handoff or
            not np.isfinite(a.diagnostic_paper_assist_stiffness) or not 1000 <= a.diagnostic_paper_assist_stiffness <= 5000):
        p.error('Attachment compliance diagnostic requires a native handoff and stiffness within1000..5000N/m')
    if a.diagnostic_add_hinge_projection and (not a.resume_handoff or
            config.get('held_wrist_hinge_projection')!={'version':'observed_crease_arc_v1'}):
        p.error('Diagnostic controller addition requires a handoff and the declared hinge projection')
    if a.diagnostic_per_joint_release and (not a.resume_handoff or
            config.get('adaptive_release_execution',{}).get('opening_evidence')!='per_joint'):
        p.error('Diagnostic release recognition change requires a handoff and per-joint evidence')
    if a.diagnostic_add_release_retreat:
        from fold_env.policy_release_retreat import RELEASE_RETREAT_V1
        if not a.resume_handoff or config.get('release_contact_retreat')!=RELEASE_RETREAT_V1:
            p.error('Diagnostic release retreat requires a handoff and the declared guard')
    if config.get('release_finger_tracking'):
        from fold_env.policy_release_tracking import RELEASE_TRACKING_CONFIGS
        if config['release_finger_tracking'] not in RELEASE_TRACKING_CONFIGS:
            p.error('Unsupported released-finger tracking contract')
    if a.diagnostic_release_tracking and (not a.resume_handoff or not config.get('release_finger_tracking')):
        p.error('Release tracking diagnostic requires a handoff and declared contract')
    if a.diagnostic_aligned_fold_hold and (not a.resume_handoff or
            config.get('contact_correction',{}).get('folded_wrist_hold_m')!=.05 or
            config.get('adaptive_release_execution',{}).get('goal_tolerance_m') not in (.05,.06)):
        p.error('Aligned fold hold requires a native handoff,5cm pressing stop and5/6cm release eligibility')
    if a.diagnostic_extend_release_horizon and (not a.resume_handoff or
            not config.get('adaptive_release_execution')):
        p.error('Diagnostic release horizon extension requires a handoff and adaptive execution')
    if a.diagnostic_near_goal_hinge_release:
        from fold_env.policy_hinge_projection import NEAR_GOAL_RELEASE_V1
        if not a.resume_handoff or config.get('near_goal_hinge_release')!=NEAR_GOAL_RELEASE_V1:
            p.error('Diagnostic hinge exit requires a handoff and the declared measured-completion rule')
    if config.get('near_goal_hinge_release') and not config.get('held_wrist_hinge_projection'):
        p.error('Near-goal hinge release requires hinge projection')
    if a.diagnostic_add_hand_separation:
        from fold_env.policy_hand_separation import OPEN_HAND_SEPARATION_V1
        if not a.resume_handoff or config.get('open_hand_separation')!=OPEN_HAND_SEPARATION_V1:
            p.error('Diagnostic hand separation requires a handoff and the declared mesh guard')
    if config.get('hand_proxy_affine_acceptance_limit') not in (None,.05):
        p.error('Only the explicit .05 meshless proxy acceptance diagnostic is supported')
    if a.diagnostic_proxy_acceptance and (not a.resume_handoff or config.get('hand_proxy_affine_acceptance_limit')!=.05):
        p.error('Proxy acceptance diagnostic requires a native handoff and declared .05 cap')
    if a.diagnostic_twist_projection:
        from fold_env.policy_hinge_projection import TWIST_PROJECTION_V2
        if not a.resume_handoff or config.get('held_wrist_hinge_projection')!=TWIST_PROJECTION_V2:
            p.error('Twist projection diagnostic requires a handoff and the declared v2 rule')
    if a.work in config['final_test_works']:p.error('Final held-out works are locked until the policy/config is frozen')
    scene_manifest=ROOT/'outputs/fold_response_v1/scenes.json'
    manifest=json.loads((scene_manifest if scene_manifest.exists() else ROOT/config['dataset']/'manifest.json').read_text())
    development=a.work in config['development_works']
    if not development and a.work not in manifest['train_works']:p.error('Unknown evaluation work')
    entries=[e for e in manifest['episodes'] if e['task']==a.work]
    if development:
        # One predetermined training environment supplies common physical parameters;
        # held-out assets supply goal geometry and a new flat sheet only.
        entries=[e for e in manifest['episodes'] if e['task']=='tulip']
    entries.sort(key=lambda e:(e['split']!='valid','nominal' not in e['id']))
    regression_case=None
    if a.regression_case:
        from fold_env.regression_evaluation import read_case
        regression_case=read_case(a.regression_case,a.regression_case_sha256)
        if (a.work,a.condition,a.seed)!=(regression_case['work'],regression_case['condition'],regression_case['seed']):
            p.error('Frozen regression task/condition/seed mismatch')
        if a.resume_handoff or (a.diagnostic_steps and not a.diagnostic_policy_ablation) or not a.regression_profile:
            p.error('Regression must execute the complete work from its fixed initial state')
        if a.regression_profile=='frozen' and config!=regression_case['runtime_config']:
            p.error('Frozen regression execution config changed')
    chosen=entries[0];source=Path(regression_case['source_environment'] if regression_case else chosen['source_run'])
    meta=json.loads((source/'episode/episode.json').read_text())
    args=json.loads((source/'physics/run_config.json').read_text())['args']
    if development:
        assets=json.loads((ROOT/'outputs/tasks/shared_diffusion_development_v1/manifest.json').read_text())[a.work]
        task_path=Path(assets['compiled']);args['paper_mesh']=assets['mesh'];args['paper_score_pattern']=str(task_path/'scoring.json')
        meta=copy.deepcopy(meta);meta['operation_assistance']={};meta['teacher_fold_grip_plan']=None;meta.pop('goal_geometry',None)
    else:task_path=Path(meta['origami_task'])
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    plan_compilation=None
    if config.get('leading_precrease_compilation'):
        from fold_env.omit_precrease import prepare_leading_precrease_task
        task_path,meta,plan_compilation=prepare_leading_precrease_task(
            task_path,out/'execution_task',args.get('paper_score_pattern'),meta)
        (out/'plan_compilation.json').write_text(json.dumps(plan_compilation,indent=2)+'\n')
    rng=np.random.default_rng(a.seed)
    variation=dict(x=0.,z=0.,yaw=0.)
    if a.condition=='perturbed':
        limits=config['perturbation']
        variation=dict(x=float(rng.uniform(-1,1)*limits['hand_translation_m']),
                       z=float(rng.uniform(-1,1)*limits['hand_translation_m']),
                       yaw=float(rng.uniform(-1,1)*limits['hand_yaw_degrees']))
    if regression_case:
        variation=dict(regression_case['initial_perturbation'])
    args.update(output_dir=str(out/'physics'),resume_from=None,stop_after=None,
        interaction_smoke=False,interaction_recovery_smoke=False,
        initial_hand_x_offset=variation['x'],initial_hand_z_offset=variation['z'],
        initial_hand_yaw_degrees=variation['yaw'],hand_affine_acceptance_limit=.02,
        hand_proxy_affine_acceptance_limit=config.get('hand_proxy_affine_acceptance_limit'))
    velocity_tolerance=config.get('solver_velocity_tolerance_override')
    if velocity_tolerance is not None:
        if not np.isfinite(velocity_tolerance) or not 0<velocity_tolerance<=.02:
            raise ValueError('Diagnostic Newton velocity tolerance must be within (0, .02]')
        # Native convergence checks the proposed maximum axis displacement
        # against velocity_tol*dt. This changes solve precision, not collision,
        # hand-speed, deformation or task-completion acceptance checks.
        args['velocity_tol']=float(velocity_tolerance)
    proxy_stiffness=config.get('hand_proxy_affine_stiffness_override')
    if proxy_stiffness is not None:
        if not np.isfinite(proxy_stiffness) or proxy_stiffness<=0:
            raise ValueError('Meshless joint proxy stiffness must be positive and finite')
        # Only the affine rigidity of surface-free joint links changes. Keep
        # official masses/inertias, surface collision bodies and all checks.
        args['hand_proxy_affine_stiffness']=float(proxy_stiffness)
    schedule=meta.get('contact_schedule',[])
    normal_resistance=config.get('hand_paper_normal_resistance_override')
    if normal_resistance is not None:
        if (not np.isfinite(normal_resistance) or not 1e6<=normal_resistance<=1e8 or
                args.get('grasp_assist_contact_mode','full')!='full'):
            raise ValueError('Normal resistance override requires full hand-paper contacts and 1e6..1e8 resistance')
        args['hand_paper_resistance']=float(normal_resistance)
    friction_override=config.get('hand_paper_friction_override')
    if friction_override is not None:
        if not np.isfinite(friction_override) or friction_override<0 or args.get('grasp_assist_contact_mode','full')!='full':
            raise ValueError('Friction override requires nonnegative friction and full normal hand-paper contacts')
    def friction_at(operation):
        if friction_override is not None:return float(friction_override)
        eligible=[s for s in schedule if s['start_operation']<=operation]
        return eligible[-1]['hand_paper_friction'] if eligible else args.get('hand_paper_friction')
    if schedule or friction_override is not None:args['hand_paper_friction']=friction_at(0)
    if config.get('paper_drag_mode_override'):
        if args.get('paper_drag_mode') not in ('unheld_only',config['paper_drag_mode_override']):
            p.error('Contact-aware release requires an unheld paper damping source')
        args['paper_drag_mode']=config['paper_drag_mode_override']
    if config.get('grip_release_strength_continuity'):
        args['preserve_grip_release_strength']=True
    from fold_env.cli_args import configuration_argv
    argv=configuration_argv(args)
    task=OrigamiTask(task_path,tolerance_m=.06,support_execution=True,
                     small_panel_operations=meta.get('operation_assistance',{}).get('small_panel_operations',[]))
    portable = os.environ.get('FOLD_PORTABLE_SCENE') == '1'
    if portable and (a.resume_handoff or a.solver_trace_window):
        raise ValueError('Native checkpoint recovery and solver tracing require a native build')
    resume=None;index=0
    if a.resume_handoff:
        index,saved_state,prior_execution=validate_handoff_resume(a.resume_handoff,a.work,source,
            manifest['dataset_sha256'],config,len(task.metadata['operations']),
            allow_hinge_projection=a.diagnostic_add_hinge_projection,
            allow_per_joint_release=a.diagnostic_per_joint_release,
            allow_release_retreat=a.diagnostic_add_release_retreat,
            allow_release_horizon=a.diagnostic_extend_release_horizon,
            allow_near_goal_hinge_release=a.diagnostic_near_goal_hinge_release,
            allow_hand_separation=a.diagnostic_add_hand_separation,
            allow_proxy_acceptance=a.diagnostic_proxy_acceptance,
            allow_twist_projection=a.diagnostic_twist_projection,
            allow_free_execution=a.diagnostic_free_execution,
            allow_held_execution=a.diagnostic_held_execution,
            allow_stalled_reach=a.diagnostic_stalled_reach,
            allow_pre_capture_hold=a.diagnostic_pre_capture_hold,
            allow_release_tracking=a.diagnostic_release_tracking,
            allow_release_continuity=a.diagnostic_release_continuity,
            allow_closed_pad_target=a.diagnostic_closed_pad_target,
            allow_capture_drag_transition=a.diagnostic_capture_drag_transition,
            allow_aligned_fold_hold=a.diagnostic_aligned_fold_hold,
            allow_captured_velocity_mask=a.diagnostic_captured_velocity_mask,
            allow_wrist_solver_backoff=a.diagnostic_wrist_solver_backoff,
            allow_joint_speed_limit=a.diagnostic_joint_speed_limit,
            allow_flip_projection=a.diagnostic_flip_projection,allow_flip_chunk=a.diagnostic_flip_chunk,
            allow_release_tolerance_alignment=a.diagnostic_align_release_tolerance,
            allow_released_unfold=a.diagnostic_released_unfold,
            allow_contact_aware_drag=a.diagnostic_contact_aware_drag,
            allow_held_release=a.diagnostic_held_release,
            allow_observed_release=a.diagnostic_observed_release,
            allow_terminal_feedback=a.diagnostic_terminal_feedback,
            allow_capture_alignment=a.diagnostic_capture_alignment,
            allow_intermediate_unfold_release=a.diagnostic_intermediate_unfold_release,
            allow_intermediate_motion=a.diagnostic_intermediate_motion,
            allow_flip_release=a.diagnostic_flip_release)
        from fold_env.learning_checkpoint import load_environment
        env=load_environment(a.resume_handoff,out/'physics',horizon=a.max_steps,
                             max_newton_iterations=a.diagnostic_newton_iterations,
                             affine_rate_tol=a.diagnostic_affine_rate_tol,
                             paper_assist_stiffness=a.diagnostic_paper_assist_stiffness,
                             paper_drag_mode=config.get('paper_drag_mode_override'),
                             preserve_grip_release_strength=True if config.get('grip_release_strength_continuity') else None)
        if a.diagnostic_proxy_acceptance:
            env.configure_proxy_acceptance(config['hand_proxy_affine_acceptance_limit'])
        args=dict(vars(env.args))
        variation=prior_execution['initial_perturbation']
        resume=dict(checkpoint=str(a.resume_handoff.resolve()),native_frame=saved_state['frame'],
                    diagnostic_held_release=config.get('adaptive_held_execution') if a.diagnostic_held_release else None,
                    starting_operation=index,source_policy_sha256=prior_execution['policy_sha256'],
                    source_condition=prior_execution['condition'],actor_rng_restarted=True,
                    original_prefix_reexecuted=False,whole_work_evaluation=False,
                    diagnostic_controller_addition='observed_crease_arc_v1' if a.diagnostic_add_hinge_projection else None,
                    diagnostic_release_evidence_override='per_joint' if a.diagnostic_per_joint_release else None,
                    diagnostic_release_retreat_addition=config.get('release_contact_retreat')
                        if a.diagnostic_add_release_retreat else None,
                    diagnostic_release_horizon_extension=config.get('adaptive_release_execution')
                        if a.diagnostic_extend_release_horizon else None,
                    diagnostic_release_tolerance_alignment=config.get('adaptive_release_execution')
                        if a.diagnostic_align_release_tolerance else None,
                    diagnostic_released_unfold=config.get('released_unfold_completion')
                        if a.diagnostic_released_unfold else None,
                    diagnostic_contact_aware_drag=config.get('paper_drag_mode_override')
                        if a.diagnostic_contact_aware_drag else None,
                    diagnostic_near_goal_hinge_release=config.get('near_goal_hinge_release')
                        if a.diagnostic_near_goal_hinge_release else None,
                    diagnostic_hand_separation_addition=config.get('open_hand_separation')
                        if a.diagnostic_add_hand_separation else None,
                    diagnostic_twist_projection=bool(a.diagnostic_twist_projection),
                    diagnostic_free_execution=config.get('adaptive_free_execution')
                        if a.diagnostic_free_execution else None,
                    diagnostic_held_execution=config.get('adaptive_held_execution')
                        if a.diagnostic_held_execution else None,
                    diagnostic_newton_iterations=a.diagnostic_newton_iterations,
                    diagnostic_affine_rate_tolerance=a.diagnostic_affine_rate_tol,
                    diagnostic_paper_assist_stiffness_npm=a.diagnostic_paper_assist_stiffness,
                    diagnostic_joint_velocity_observation=config.get('joint_velocity_observation')
                        if a.diagnostic_captured_velocity_mask else None,
                    diagnostic_flip_chunk=config.get('flip_chunk_execution') if a.diagnostic_flip_chunk else None,
                    diagnostic_flip_projection=config.get('flip_wrist_projection') if a.diagnostic_flip_projection else None,
                    diagnostic_wrist_solver_backoff=config.get('wrist_solver_backoff')
                        if a.diagnostic_wrist_solver_backoff else None,
                    diagnostic_joint_speed_limit_rad_s=config.get('joint_speed_limit_rad_s')
                        if a.diagnostic_joint_speed_limit else None,
                    diagnostic_stalled_reach=config.get('contact_correction',{}).get('stalled_reach')
                        if a.diagnostic_stalled_reach else None,
                    diagnostic_proxy_acceptance_limit=config.get('hand_proxy_affine_acceptance_limit')
                        if a.diagnostic_proxy_acceptance else None)
        if a.diagnostic_intermediate_unfold_release:
            resume['diagnostic_intermediate_unfold_release']=config['intermediate_unfold_release']
        if a.diagnostic_capture_alignment:
            resume['diagnostic_capture_alignment']=config['grasp_capture_alignment']
        if a.diagnostic_pre_capture_hold:
            resume['diagnostic_pre_capture_hold']=config.get('contact_correction',{}).get('pre_capture_wrist_hold')
        if a.diagnostic_closed_pad_target:
            resume['diagnostic_closed_pad_target']=config['contact_correction']['closed_pad_target']
        if a.diagnostic_capture_drag_transition:
            resume['diagnostic_capture_drag_transition']=config['capture_drag_transition']
        if a.diagnostic_paper_assist_stiffness is not None:
            # Check the actual restored spring coefficients, not just args:
            # native recovery must not silently reinstate the source stiffness.
            from uipc import view
            mass=1000.*np.asarray(view(env.c['paper_slot'].geometry().vertices().find('volume'))).reshape(-1)
            stiffness=env.base_assist_strength*mass/env.args.dt**2
            if not np.allclose(stiffness,a.diagnostic_paper_assist_stiffness,rtol=1e-7,atol=1e-7):
                raise RuntimeError('Restored attachment stiffness differs from the requested diagnostic')
            resume['verified_attachment_stiffness_npm']=dict(minimum=float(stiffness.min()),maximum=float(stiffness.max()))
    elif a.resume_demonstration_boundary:
        boundary=a.resume_demonstration_boundary.resolve()
        saved=json.loads((boundary/'learning_checkpoint.json').read_text())
        state=saved['rollout_state'];index=state.get('next_operation')
        if (boundary.parent!=source.resolve()/'checkpoints' or
                state.get('controller')!='material_goal_teacher' or
                Path(state.get('task','')).resolve()!=task_path.resolve() or
                type(index) is not int or not 0<index<len(task.metadata['operations']) or
                boundary.name!=f'before_operation_{index:03d}'):
            raise ValueError('Demonstration boundary source/task/operation mismatch')
        if any(value.get('ids') for value in (saved.get('grasp_assist_state') or {}).values()):
            raise ValueError('Demonstration takeover must start at a released boundary')
        from fold_env.learning_checkpoint import load_environment
        env=load_environment(boundary,out/'physics',horizon=a.max_steps)
        # load_environment verifies backend and every restored observation to 1e-7.
        # Keep native source physics; config must declare the same contact values.
        args=dict(vars(env.args))
        if (friction_override is not None and args['hand_paper_friction']!=friction_override or
                normal_resistance is not None and args['hand_paper_resistance']!=normal_resistance):
            raise ValueError('Demonstration takeover must declare its preserved native contact physics')
        if config.get('hand_proxy_affine_acceptance_limit') is not None:
            env.configure_proxy_acceptance(config['hand_proxy_affine_acceptance_limit'])
        variation=dict(x=args.get('initial_hand_x_offset',0.),z=args.get('initial_hand_z_offset',0.),
                       yaw=args.get('initial_hand_yaw_degrees',0.))
        resume=dict(checkpoint=str(boundary),native_frame=saved['frame'],starting_operation=index,
                    source='native_demonstration_boundary',actor_rng_restarted=True,
                    original_prefix_reexecuted=False,whole_work_evaluation=False,
                    native_observation_restore_verified=True,teacher_suffix_loaded=False)
        (out/'native_takeover.json').write_text(json.dumps(resume,indent=2)+'\n')
    elif portable:
        from fold_env.portable_scene import flat_scene
        env=flat_scene(meta,args,config,variation,a.max_steps)
    else:
        env=create_scene(argv,environment_factory=lambda c:HandPaperEnv(c,1,a.max_steps,
            meta['workspace_bounds'],meta['action_scale']))
    if config.get('grasp_release_observation'):
        env.grasp_assist.config['release_observation']=config['grasp_release_observation']
    if config.get('capture_drag_transition'):
        if env.capture_drag_transition is None:
            if any(env.grasp_assist.counts().values()):
                raise ValueError('Adding capture drag requires a released native boundary')
            env.configure_capture_drag(config['capture_drag_transition'])
        elif env.capture_drag_transition.config!=config['capture_drag_transition']:
            raise ValueError('Restored capture drag differs from the declared profile')
    if config.get('grasp_capture_alignment'):
        env.grasp_assist.config['capture_alignment']=config['grasp_capture_alignment']
    contact_verification=None
    if not portable and (friction_override is not None or normal_resistance is not None):
        from uipc import view,builtin
        paper_id=int(np.asarray(view(env.c['paper_slot'].geometry().meta().find(builtin.contact_element_id))).reshape(-1)[0])
        table=env.c['scene'].contact_tabular();count_contacts=0
        for contact in env.c['all_hand_contacts']:
            pair=table.at(paper_id,contact.id())
            expected_resistance=args.get('hand_paper_resistance',1e8)
            expected_friction=args.get('hand_paper_friction',.6)
            if expected_friction is None:expected_friction=.6
            if not pair.is_enabled() or pair.resistance()!=expected_resistance or pair.friction_rate()!=expected_friction:
                raise RuntimeError('Hand-paper normal contact or friction differs from the declared evaluation profile')
            count_contacts+=1
        contact_verification=dict(pairs=count_contacts,normal_enabled=True,normal_resistance=expected_resistance,friction=expected_friction)
    # Retain explicitly allowed acceptance envelopes from the training scene.
    for key in ('strain_envelope','fine_mesh_envelope'):
        value=meta['grasp_assist']['scored_paper'].get(key)
        if value is not None:env.grasp_assist.config['scored_paper'][key]=value
    features=LearningEnv(env,task=task)
    if not portable:
        features.reset()
    raw=env.observe()
    demo_mode=config.get('simulation_mode')
    demo_description=None
    if demo_mode is not None:
        from fold_env.kinematic_demo import MODE,enable_kinematic_demo
        if demo_mode!=MODE:
            raise ValueError('Unknown simplified simulation mode')
        if (resume or a.save_handoffs or a.save_goal_entries or a.save_diagnostic_stall_checkpoints
                or a.save_diagnostic_checkpoint_steps):
            raise ValueError('Simplified demos start fresh and cannot export native physics checkpoints')
        demo_description=enable_kinematic_demo(env,dt=config.get('demo_dt',.005))
        if os.environ.get('FOLD_GEOMETRY_BOUNDS')=='1':
            env.enable_broad_phase()
            demo_description['broad_phase']=True
        contact_verification=dict(normal_enabled=False,scope='Geometric pinch model; full contact dynamics disabled')
    capture_signal=config.get('capture_observation','legacy_contact_or_attachment')
    if capture_signal not in ('legacy_contact_or_attachment','assisted_attachment'):
        raise ValueError('Unknown grasp observation contract')
    capture_from_attachments=capture_signal=='assisted_attachment'
    helper=PolicyAssistance(env,features,task,meta,development,
                            capture_hold_seconds=config.get('panel_capture_stable_seconds',.1),
                            capture_from_attachments=capture_from_attachments,
                            fold_assistance_profile=config.get('fold_assistance_profile'),
                            bimanual_fold=bool(config.get('bimanual_fold_assistance')))
    count=len(task.metadata['operations']);goal=helper.begin(index,raw)
    rng_manifest=None
    if a.resume_actor_rng is not None:
        from fold_env.policy_rng_checkpoint import read_rng_checkpoint
        _,rng_manifest=read_rng_checkpoint(a.resume_actor_rng,dict(work=a.work,next_operation=index,
            native_frame=int(env.world.frame()),policy_sha256=policy_digest,source_seed=a.seed))
        resume.update(actor_rng_restarted=False,actor_rng_restored=True,
            actor_rng_artifact=str(a.resume_actor_rng.resolve()),actor_rng_state_sha256=rng_manifest['state_sha256'],
            actor_restore_scope='Goal-reset policy stream only; native continuation equivalence requires separate verification')
    return_command=bool(config.get('contact_correction',{}).get('decode_near_closed_pinch') or config.get('open_hand_clearance') or config.get('adaptive_release_execution') or config.get('open_hand_separation'))
    actor=ActorProcess(Path(a.policy).resolve(),out,a.seed,a.actor_device,return_command=return_command,
                       trace_plans=out/'actor_plan_trace.npz' if a.trace_actor_plans or not a.diagnostic_steps else None,
                       held_execution=config.get('adaptive_held_execution'),
                       free_execution=config.get('adaptive_free_execution'),
                       joint_velocity_observation=config.get('joint_velocity_observation'),
                       joint_speed_limit_rad_s=config.get('joint_speed_limit_rad_s'),
                       initial_rng_state=a.resume_actor_rng,
                       release_execution=config.get('adaptive_release_execution'),
                       regression_runtime=Path(a.config).resolve() if a.regression_profile=='frozen' else None,
                       command_timing=config.get('command_timing'),
                       execution_dt=env.args.dt if demo_mode else None)
    actor_contract=actor.call(None)
    if actor_contract.get('command_timing')!=config.get('command_timing'):
        actor.close();raise ValueError('Rollout and worker waypoint timing contracts differ')
    if actor_contract.get('initial_rng_state_sha256')!=(rng_manifest['state_sha256'] if rng_manifest else None):
        actor.close();raise ValueError('Worker did not restore the verified actor RNG state')
    control=actor_contract['control_contract']
    if actor_contract.get('adaptive_release_execution')!=config.get('adaptive_release_execution'):
        actor.close();raise ValueError('Rollout and checkpoint release execution contracts differ')
    if actor_contract.get('adaptive_held_execution')!=config.get('adaptive_held_execution'):
        actor.close();raise ValueError('Rollout and worker held execution contracts differ')
    if actor_contract.get('adaptive_free_execution')!=config.get('adaptive_free_execution'):
        actor.close();raise ValueError('Rollout and worker free execution contracts differ')
    if actor_contract.get('joint_velocity_observation')!=config.get('joint_velocity_observation'):
        actor.close();raise ValueError('Rollout and worker velocity observation contracts differ')
    if (actor_contract.get('deployment_limits')!=effective_limits or
            actor_contract.get('joint_speed_limit_rad_s')!=config.get('joint_speed_limit_rad_s')):
        actor.close();raise ValueError('Rollout and worker effective velocity limits differ')
    if control['dt']!=env.args.dt or not np.array_equal(control['action_scale'],env.action_scale):
        actor.close();raise ValueError('Policy and actual simulator use different control units')
    contact_controller=None;contact_metadata=None
    if config.get('contact_correction'):
        from fold_env.policy_contact_control import ContactCorrection
        contact_config=config['contact_correction']
        calibration_path=ROOT/contact_config['calibration']
        calibration=json.loads(calibration_path.read_text())
        if calibration['dataset_sha256']!=manifest['dataset_sha256'] or calibration['source_split']!='train':
            actor.close();raise ValueError('Contact calibration must come from this training split')
        contact_controller=ContactCorrection(contact_config,calibration,env.grasp_assist.markers,
            env.action_scale,env.args.dt,config['deployment_limits'],kinematics=env.grasp_assist.kinematics)
        contact_metadata=dict(config=contact_config,calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
            scope='Hybrid common geometric robot contact correction; no paper teleport or reference robot trajectory')
    clearance_controller=None
    if config.get('open_hand_clearance'):
        from fold_env.policy_clearance import OpenHandClearance
        if env.hand_floor_vertices is None:
            raise ValueError('Clearance controller requires actual hand surface geometry')
        clearance_controller=OpenHandClearance(env.hand_floor_vertices,env.action_scale,config['open_hand_clearance'],
            broad_phase=bool(demo_mode and os.environ.get('FOLD_GEOMETRY_BOUNDS')=='1'))
    retreat_controller=None
    if config.get('release_contact_retreat'):
        from fold_env.policy_release_retreat import ReleasedContactRetreat
        if env.hand_floor_vertices is None or not config.get('adaptive_release_execution'):
            actor.close();raise ValueError('Release retreat requires actual surfaces and learned opening evidence')
        retreat_controller=ReleasedContactRetreat(env.hand_floor_vertices,env.action_scale,
                                                  config['release_contact_retreat'])
    separation_controller=None
    release_tracking_controller=None
    if config.get('release_finger_tracking'):
        from fold_env.policy_release_tracking import ReleasedFingerTracking
        if not config.get('adaptive_release_execution'):
            actor.close();raise ValueError('Finger tracking guard requires learned opening evidence')
        release_tracking_controller=ReleasedFingerTracking(env.action_scale,env.args.dt,
            config['deployment_limits']['joint_rad_s'],config['release_finger_tracking'])
    release_contact_pause=None
    if config.get('release_contact_finger_pause'):
        from fold_env.release_continuity import ReleasedFingerContactPause
        release_contact_pause=ReleasedFingerContactPause(env.action_scale,config['release_contact_finger_pause'])
    if config.get('open_hand_separation'):
        from fold_env.policy_hand_separation import OpenHandSeparation
        if env.hand_floor_vertices is None:
            actor.close();raise ValueError('Hand separation requires actual surface vertices')
        separation_controller=OpenHandSeparation(env.hand_floor_vertices,env.action_scale,
            config['deployment_limits'],config['open_hand_separation'])
    terminal_feedback=None
    if config.get('terminal_fold_feedback'):
        from fold_env.policy_fold_feedback import TerminalFoldFeedback
        terminal_feedback=TerminalFoldFeedback(env.action_scale,env.args.dt,
            config['deployment_limits'],config['terminal_fold_feedback'])
    hinge_controller=None
    if config.get('held_wrist_hinge_projection'):
        from fold_env.policy_hinge_projection import HingeWristProjection, TWIST_PROJECTION_V2
        if (config['held_wrist_hinge_projection'] not in ({'version':'observed_crease_arc_v1'},TWIST_PROJECTION_V2) or
                contact_controller is None or not contact_config.get('decode_near_closed_pinch') or
                config.get('fold_assistance_profile')!='goal_reference_hinge_v1'):
            actor.close();raise ValueError('Hinge projection requires the declared capture/pinch and crease-hinge profile')
        hinge_controller=HingeWristProjection(env.action_scale,env.args.dt,config['deployment_limits'],
                                             calibration,contact_config['pose_tolerance_degrees'],
                                             config.get('near_goal_hinge_release'),
                                             config['held_wrist_hinge_projection']==TWIST_PROJECTION_V2,
                                             bimanual=bool(config.get('bimanual_fold_assistance')))
    flip_controller=None
    if config.get('flip_wrist_projection'):
        from fold_env.policy_flip_projection import FlipWristProjection
        if contact_controller is None or 'flip_carry' not in env.grasp_assist.config:
            actor.close();raise ValueError('Flip projection requires captured-wrist carry and pinch calibration')
        flip_controller=FlipWristProjection(env.action_scale,env.args.dt,config['deployment_limits'],
            calibration,contact_config['pose_tolerance_degrees'])
    wrist_backoff=None
    if config.get('wrist_solver_backoff'):
        from fold_env.policy_wrist_backoff import WristSolverBackoff
        wrist_backoff=WristSolverBackoff(env.args.dt,config['wrist_solver_backoff'])
    def encode():
        return augment_observation(features.encoder.encode(raw,goal,features.crease.features()),goal,task.sample_uv,
            env.grasp_assist.config['scored_paper']['segments'],[0.,0.,float(index==count-1),1.,1.],max_pattern_segments=64)
    obs=encode()
    compact_ticks=bool(demo_mode and os.environ.get('FOLD_COMPACT_TICKS')=='1')
    np.savez_compressed(out/'initial_observation.npz',**obs)
    np.savez_compressed(out/f'operation_{index:02d}_initial_observation.npz',**obs)
    handoff=config.get('handoff_contract',{})
    palm_tolerance=handoff.get('open_palm_degrees')
    hold_seconds=float(handoff.get('stable_seconds',.35))
    if hold_seconds<=0 or (palm_tolerance is not None and not 0<float(palm_tolerance)<=15):
        actor.close();raise ValueError('Invalid learned-policy handoff contract')
    motion_contract=handoff.get('wrist_motion')
    wrist_history=None
    if motion_contract:
        from fold_env.policy_handoff import wrist_motion
        if min(motion_contract[k] for k in ('window_seconds','translation_m_s','rotation_rad_s'))<=0:
            actor.close();raise ValueError('Invalid observed wrist motion gate')
        wrist_history=deque(maxlen=max(2,int(np.ceil(motion_contract['window_seconds']/env.args.dt))+1))
        wrist_history.append((0,raw['hand_transforms'][:,0].copy()))
    hands=[raw['hand_transforms'].copy()];papers=[raw['paper_positions'].copy()];times=[0.]
    records=[];reports=[];grasp_events=[];last_holds=(0,0)
    actual_grasp_events=[];last_actual_grasps=(0,0)
    release_ready_frames=0;release_plan_events=[];last_plan_tick=None
    practical_unfold_ready=False
    adaptive_release=config.get('adaptive_release_execution')
    if adaptive_release and not (0<adaptive_release['goal_tolerance_m']<=.06 and
        0<adaptive_release['paper_speed_m_s']<=.05 and 0<adaptive_release['stable_seconds']<=2):
        raise ValueError('Invalid observed fold-stability contract for release execution')
    grasp_seen=False;stable=0;operation_start=0;completed=False;failure=None
    saved_goal_entries=set()
    start=time.monotonic();steps=0;done=0.
    record_stride=max(1,round(.1/env.args.dt))
    effective=dict(work=a.work,category='task_generalization_development' if development else
        ('state_generalization' if a.condition=='perturbed' else 'training_completion'),
        seed=a.seed,condition=a.condition,initial_perturbation=variation,source_environment=str(source),
        regression_case_id=regression_case['id'] if regression_case else None,
        regression_profile=a.regression_profile,
        regression_history_extension=actor_contract.get('regression_history_extension'),
        inference_prediction_steps=actor_contract.get('inference_prediction_steps'),
        intermediate_handoff_motion=config.get('intermediate_handoff_motion'),
        flip_release_execution=config.get('flip_release_execution'),
        policy=str(Path(a.policy).resolve()),policy_sha256=hashlib.sha256(Path(a.policy).read_bytes()).hexdigest(),
        command_timing=config.get('command_timing'),
        grasp_assist=copy.deepcopy(env.grasp_assist.config),actual_scene_args=args,
        source_contact_schedule=schedule,
        friction_execution='fixed_declared_override' if friction_override is not None else 'source_schedule_at_observed_operation_boundaries',
        hand_paper_friction_override=friction_override,normal_contact_verification=contact_verification,
        hand_paper_normal_resistance_override=normal_resistance,
        solver_velocity_tolerance_override=velocity_tolerance,
        friction_transitions=[],save_handoff_checkpoints=a.save_handoffs,
        save_goal_entry_checkpoints=a.save_goal_entries,
        save_stall_checkpoints=a.save_diagnostic_stall_checkpoints,
        stall_checkpoint_limit=3 if a.save_diagnostic_stall_checkpoints else 0,
        handoff_contract=dict(open_palm_degrees=palm_tolerance,stable_seconds=hold_seconds,
                              wrist_motion=motion_contract,
                              scope='Observed acceptance only; no robot action override'),
        assistance_activation=f'observed_capture_{helper.capture_hold_seconds:g}s; no teacher clock',
        capture_observation=capture_signal,
        fold_assistance_profile=config.get('fold_assistance_profile','source_operation_profile'),
        hold_count_semantics='holds/grasp_events include native contact availability; actual_grasp_events record acquired assisted attachments only',
        learned_robot_actions_only=all(c is None for c in (contact_controller,clearance_controller,
            retreat_controller,release_tracking_controller,release_contact_pause,hinge_controller,flip_controller,
            separation_controller,terminal_feedback,wrist_backoff)),contact_controller=contact_metadata,
        open_hand_clearance=config.get('open_hand_clearance'),
        release_contact_retreat=config.get('release_contact_retreat'),
        release_finger_tracking=config.get('release_finger_tracking'),
        grip_release_strength_continuity=config.get('grip_release_strength_continuity'),
        release_contact_finger_pause=config.get('release_contact_finger_pause'),
        held_wrist_hinge_projection=config.get('held_wrist_hinge_projection'),
        bimanual_fold_assistance=config.get('bimanual_fold_assistance'),
        near_goal_hinge_release=config.get('near_goal_hinge_release'),
        open_hand_separation=config.get('open_hand_separation'),
        hand_proxy_affine_acceptance_limit=config.get('hand_proxy_affine_acceptance_limit'),
        adaptive_release_execution=adaptive_release,
        grasp_release_observation=config.get('grasp_release_observation'),
        grasp_capture_alignment=config.get('grasp_capture_alignment'),
        terminal_fold_feedback=config.get('terminal_fold_feedback'),
        intermediate_unfold_release=config.get('intermediate_unfold_release'),
        leading_precrease_compilation=config.get('leading_precrease_compilation'),
        plan_compilation=plan_compilation,
        adaptive_held_execution=config.get('adaptive_held_execution'),
        adaptive_free_execution=config.get('adaptive_free_execution'),
        joint_velocity_observation=config.get('joint_velocity_observation'),
        wrist_solver_backoff=config.get('wrist_solver_backoff'),
        flip_wrist_projection=config.get('flip_wrist_projection'),
        flip_chunk_execution=config.get('flip_chunk_execution'),
        bimanual_fold_chunk_execution=config.get('bimanual_fold_chunk_execution'),
        held_goal_replanning=config.get('held_goal_replanning'),
        released_unfold_completion=config.get('released_unfold_completion'),
        paper_drag_mode_override=config.get('paper_drag_mode_override'),
        capture_drag_transition=config.get('capture_drag_transition'),
        joint_speed_limit_rad_s=config.get('joint_speed_limit_rad_s'),
        deployment_limits=actor_contract.get('deployment_limits'),
        solver_trace_window=a.solver_trace_window,
        teacher_interventions=0,diagnostic=bool(a.diagnostic_steps),handoff_resume=resume)
    if demo_description:
        effective['compact_ticks']=compact_ticks
        effective['fast_ddim']=os.environ.get('FOLD_FAST_DDIM')=='1'
        effective.update(simulation_mode=demo_mode,simplified_simulation=demo_description,
                         simulation_dt=env.args.dt,full_physics_validation=False)
        effective['demo_handoff_geometry_tolerance_m']=demo_handoff_tolerance
        effective['demo_intermediate_unfold_geometry_tolerance_m']=demo_unfold_tolerance
        effective['initialization_scene_dt']=args['dt']
        effective['actual_scene_args']=dict(args,dt=env.args.dt)
        import shutil
        provenance_files=[*sorted((ROOT/'fold_env').glob('*.py')),
            ROOT/'scripts/rollout_shared_diffusion.py',ROOT/'scripts/shared_diffusion_worker.py',
            ROOT/'scripts/validate_uipc_hand_joints.py',ROOT/'scripts/run_uipc_direct_python.sh']
        hashes={}
        for path in provenance_files:
            relative=str(path.relative_to(ROOT));destination=out/'source_snapshot'/relative
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,destination)
            hashes[relative]=hashlib.sha256(destination.read_bytes()).hexdigest()
        effective['execution_source_sha256']=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
        (out/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    effective['policy_ablation']=a.diagnostic_policy_ablation
    if a.diagnostic_policy_ablation:
        effective['policy_ablation_operation']=a.diagnostic_policy_ablation_operation
    (out/'execution.json').write_text(json.dumps(effective,indent=2)+'\n')
    def save_geometry():
        arr=np.asarray(hands)
        for name,arrays in [('trajectory',dict(left=arr[:,0],right=arr[:,1],timestamps=times)),
                            ('paper_trajectory',dict(positions=np.asarray([papers[0],*papers]),triangles=env.c['paper_faces']))]:
            temp=out/(name+'.tmp.npz');np.savez_compressed(temp,**arrays);temp.replace(out/(name+'.npz'))
    def save_preview():
        # A small last-valid-state snapshot allows Newton inspection while the
        # next contact solve is expensive. Matching stamps prevent mixed frames.
        transforms=raw['hand_transforms']
        for name,arrays in [
            ('preview_trajectory',dict(left=transforms[None,0],right=transforms[None,1],
                                      timestamps=[steps*env.args.dt],physical_step=steps)),
            ('preview_paper_trajectory',dict(positions=np.asarray([papers[0],raw['paper_positions']]),
                                            triangles=env.c['paper_faces'],physical_step=steps))]:
            temp=out/(name+'.tmp.npz');np.savez(temp,**arrays);temp.replace(out/(name+'.npz'))
    save_preview()
    requested_stop=[]
    def request_stop(signum,frame):
        # A flag survives native binding code that may catch/clear Python
        # exceptions raised by the default SIGINT handler. Save at a valid step.
        requested_stop.append(int(signum))
    for signum in (signal.SIGINT,signal.SIGTERM):signal.signal(signum,request_stop)
    solver_trace_active=False
    ablation_event=None
    last_diagnostic_snapshot=-100000;automatic_diagnostic_snapshots=0
    try:
        while steps<a.max_steps:
            if requested_stop:
                failure=f'stopped_by_signal_{requested_stop[0]}';break
            if steps%20==0 and (out/'stop.request.json').exists():
                failure='stopped_by_request_file';break
            if time.monotonic()-start>a.wall_seconds:failure='wall_budget';break
            if a.solver_trace_window:
                tracing=a.solver_trace_window[0]<=steps<a.solver_trace_window[1]
                if tracing!=solver_trace_active:
                    from uipc import Logger
                    Logger.set_level(Logger.Level.Info if tracing else Logger.Level.Warn)
                    solver_trace_active=tracing
                    print(json.dumps(dict(event='solver_trace_level',step=steps,enabled=tracing)),flush=True)
            helper.update(raw)
            # This is exactly the state just measured after the previous env.step.
            # Discard the cached measurement on each new goal.
            cached=measure if compact_ticks and steps>operation_start else None
            unfold_tolerance=intermediate_unfold_tolerance(config.get('intermediate_unfold_release'),goal.operation,index==count-1)
            execution_context=dict(fold_stable=bool(adaptive_release and
                release_ready_frames*env.args.dt>=adaptive_release['stable_seconds']))
            if adaptive_release and adaptive_release.get('continuation_guard'):
                from fold_env.held_chunk_execution import release_continuation_allowed
                release_measure=cached or goal.measure(features.sampler.sample(raw['paper_positions']),
                                                       features.sampler.sample(raw['paper_velocity']))
                execution_context['release_continuation_allowed']=release_continuation_allowed(
                    goal.operation,release_measure,adaptive_release['continuation_guard'],
                    flip_release=config.get('flip_release_execution')) or practical_unfold_ready or intermediate_unfold_release_ready(
                        config.get('intermediate_unfold_release'),goal.operation,index==count-1,
                        release_measure,adaptive_release['continuation_guard']['paper_speed_m_s'])
            if config.get('adaptive_held_execution'):
                from fold_env.held_chunk_execution import held_execution_context
                captures=env.grasp_assist.counts()
                panel=env.grasp_assist.config.get('fold_panel_carry',{})
                execution_context.update(held_execution_context(captures,panel,goal.operation,
                    flip_enabled=bool(config.get('flip_chunk_execution')),
                    bimanual_fold_enabled=bool(config.get('bimanual_fold_chunk_execution'))))
                if config.get('held_goal_replanning') and execution_context['held_fold']:
                    from fold_env.held_chunk_execution import held_goal_replan
                    current_measure=goal.measure(features.sampler.sample(raw['paper_positions']),
                        features.sampler.sample(raw['paper_velocity']))
                    refresh=held_goal_replan(goal.operation,current_measure,adaptive_release['goal_tolerance_m'])
                    if unfold_tolerance is not None:
                        refresh=refresh or max(current_measure['moving_error_m'],current_measure['fixed_error_m'])<unfold_tolerance
                    execution_context['held_goal_replan']=refresh
                    if refresh:
                        # Replan using the current observation. Do not change
                        # learned targets, hinge projection, or release readiness.
                        execution_context['held_fold']=False
            if config.get('adaptive_free_execution'):
                captures=env.grasp_assist.counts();contacts=env.grasp_holds()
                execution_context['free_open']=bool(captures['right']==0 and captures['left']==0 and
                    contacts['right']==0 and contacts['left']==0 and
                    np.max(np.abs(raw['joint_positions']))<=np.deg2rad(config['adaptive_free_execution']['open_palm_degrees']))
            prediction=actor.call((obs,execution_context) if adaptive_release else obs)
            action,done=prediction[:2]
            intended_command=prediction[2] if return_command else None
            captures=env.grasp_assist.counts()
            ablation_ready=(a.diagnostic_policy_ablation=='hold_current' or
                (a.diagnostic_policy_ablation=='hold_after_capture' and
                 (all(captures.values()) if goal.operation=='flip' else any(captures.values()))))
            ablation_ready=ablation_ready and index>=a.diagnostic_policy_ablation_operation
            if a.diagnostic_policy_ablation and (ablation_event is not None or ablation_ready):
                if ablation_event is None:
                    ablation_event=dict(step=steps,operation=index,captures=dict(captures),
                        measure=goal.measure(features.sampler.sample(raw['paper_positions']),
                                             features.sampler.sample(raw['paper_velocity'])),
                        scope='Hold current commands before assistance; all assistance remains enabled')
                    effective['policy_ablation_event']=ablation_event
                    (out/'policy_ablation_event.json').write_text(json.dumps(ablation_event,indent=2)+'\n')
                action=np.zeros_like(action)
                intended_command=raw['targets'].copy() if return_command else None
            if adaptive_release:
                plan=copy.deepcopy(prediction[3])
                if ablation_event is not None:
                    plan['release_committed']=False
                    plan['release_evidence']={'opening_hands':[False,False]}
                if plan['tick']!=last_plan_tick:
                    release_plan_events.append(dict(step=steps,operation=index,**plan))
                    with (out/'release_plan_events.jsonl').open('a') as log:
                        log.write(json.dumps(release_plan_events[-1])+'\n')
                    last_plan_tick=plan['tick']
            proposed_action=np.asarray(action).copy()
            if contact_controller is not None:
                capture_counts=env.grasp_assist.counts() if capture_from_attachments else env.grasp_holds()
                fold_measure=None
                if contact_config.get('folded_wrist_hold_m') and goal.operation in ('fold','unfold'):
                    fold_measure=cached or goal.measure(features.sampler.sample(raw['paper_positions']),
                                              features.sampler.sample(raw['paper_velocity']))
                action=contact_controller.apply(action,raw,capture_counts,env.grasp_assist.capture_allowed,index,steps,
                                                intended_command=intended_command,fold_measure=fold_measure,
                                                operation_kind=goal.operation)
            if clearance_controller is not None:
                action=clearance_controller.apply(action,raw,env.grasp_assist.counts(),steps,intended_command)
            if retreat_controller is not None:
                opening=(plan.get('release_evidence') or {}).get('opening_hands',[False,False])
                action=retreat_controller.apply(action,raw,env.grasp_assist.counts(),env.grasp_holds(),
                    opening if plan.get('release_committed') else [False,False],
                    execution_context['fold_stable'],index,steps)
            if wrist_backoff is not None:
                # Scale before hinge projection so the latter still computes
                # an exact incremental crease arc, not a scaled chord. The
                # final hand-separation guard retains its safety authority.
                captured=env.grasp_assist.counts()
                captured_hinge=(env.grasp_assist.config.get('fold_panel_carry',{}).get('constraint_frame')
                                =='observed_crease_hinge_v1')
                action=wrist_backoff.apply(action,index,steps,
                    captured_hinge=[captured_hinge and captured[s]>0 for s in ('left','right')])
            if release_tracking_controller is not None:
                opening=(plan.get('release_evidence') or {}).get('opening_hands',[False,False])
                action=release_tracking_controller.apply(action,raw,env.grasp_assist.counts(),env.grasp_holds(),
                    opening if plan.get('release_committed') else [False,False],
                    execution_context['fold_stable'],index,steps)
            if hinge_controller is not None:
                hinge_measure=(goal.measure(features.sampler.sample(raw['paper_positions']),
                    features.sampler.sample(raw['paper_velocity'])) if config.get('near_goal_hinge_release') else None)
                action=hinge_controller.apply(action,raw,env.grasp_assist.counts(),
                    env.grasp_assist.config.get('fold_panel_carry',{}),intended_command,index,steps,
                    measure=hinge_measure)
            if release_contact_pause is not None:
                action=release_contact_pause.apply(action,env.grasp_assist.counts(),env.grasp_holds(),index,steps)
            if terminal_feedback is not None:
                action=terminal_feedback.apply(action,raw,env.grasp_assist.counts(),
                    env.grasp_assist.config.get('fold_panel_carry',{}),goal,
                    features.sampler.sample(raw['paper_positions']),hinge_controller.active,index,steps,
                    unfold_hold_tolerance=unfold_tolerance)
            if flip_controller is not None:
                action=flip_controller.apply(action,raw,env.grasp_assist.counts(),intended_command,
                    goal.operation,index,steps)
            if separation_controller is not None:
                action=separation_controller.apply(action,raw,env.grasp_assist.counts(),intended_command,steps)
            raw,_,terminated,truncated,info=env.step(action);steps+=1
            if terminated:failure=dict(kind='physics',detail=info);break
            if wrist_backoff is not None:
                wrist_backoff.observe_valid_solve(info['solver']['newton_iterations'],steps)
            if steps%20==0 or info.get('wall_seconds',0.)>=1.:
                solver=info.get('solver',{})
                heartbeat=dict(step=steps,operation=index,wall_seconds=time.monotonic()-start,
                    native_step_wall_seconds=info.get('wall_seconds'),
                    newton_iterations=solver.get('newton_iterations'),
                    last_line_search_alpha=solver.get('last_line_search_alpha'),
                    hand_affine_strain=info.get('hand_affine_strain'))
                heartbeat.update(hand_surface_affine_strain=info.get('hand_surface_affine_strain'),
                    hand_proxy_affine_strain=info.get('hand_proxy_affine_strain'))
                temp=out/'physics_heartbeat.tmp.json'
                temp.write_text(json.dumps(heartbeat)+'\n');temp.replace(out/'physics_heartbeat.json')
            holds=env.grasp_holds();pair=(holds['left'],holds['right'])
            actual_grasps=env.grasp_assist.counts()
            actual_pair=(actual_grasps['left'],actual_grasps['right'])
            if actual_pair!=last_actual_grasps:
                actual_grasp_events.append(dict(step=steps,operation=index,left=actual_pair[0],right=actual_pair[1]))
                last_actual_grasps=actual_pair
            if pair!=last_holds:
                grasp_events.append(dict(step=steps,operation=index,left=pair[0],right=pair[1]));last_holds=pair
            grasp_seen=grasp_seen or sum(actual_pair if capture_from_attachments else pair)>0
            measure=goal.measure(features.sampler.sample(raw['paper_positions']),features.sampler.sample(raw['paper_velocity']))
            automatic_snapshot=(a.save_diagnostic_stall_checkpoints and automatic_diagnostic_snapshots<3 and
                steps-last_diagnostic_snapshot>=200 and info['solver']['newton_iterations']>=100)
            if steps in a.save_diagnostic_checkpoint_steps or automatic_snapshot:
                from fold_env.learning_checkpoint import save_checkpoint
                checkpoint=out/f'diagnostic_state_{steps:06d}'
                before_save=env.observe()
                saved=False
                try:
                    save_checkpoint(env,features,checkpoint,dict(work=a.work,operation=index,policy_step=steps,
                        source_environment=str(source),policy_sha256=policy_digest,
                        scope='Accepted native diagnostic snapshot; actor/controller history is not checkpointed'))
                    saved=True
                except Exception as error:
                    (out/f'diagnostic_state_{steps:06d}_save_error.json').write_text(json.dumps(
                        dict(error=repr(error),checkpoint_usable=False))+'\n')
                errors={k:float(np.max(np.abs(env.observe()[k]-v))) for k,v in before_save.items()}
                if max(errors.values())>1e-7:raise RuntimeError('Diagnostic save changed physical observations')
                if saved:
                    (checkpoint/'save_state_verification.json').write_text(json.dumps(dict(errors=errors))+'\n')
                    np.savez_compressed(checkpoint/'encoded_observation.npz',**encode())
                    trace=out/'actor_plan_trace.npz'
                    if trace.exists():
                        import shutil
                        shutil.copyfile(trace,checkpoint/'actor_plan_trace.npz')
                if automatic_snapshot:
                    last_diagnostic_snapshot=steps
                    automatic_diagnostic_snapshots+=1
            if (a.save_goal_entries and index not in saved_goal_entries and
                    goal.operation in ('fold','unfold') and sum(actual_pair)>0 and
                    max(measure['moving_error_m'],measure['fixed_error_m'])<.06):
                # A diagnostic physical snapshot, not a released policy handoff.
                # Keep its goal and attachment configuration; no helper reset.
                saved_goal_entries.add(index)
                before_save=env.observe()
                checkpoint=out/f'goal_entry_{index:02d}'
                try:
                    from fold_env.learning_checkpoint import save_checkpoint
                    save_checkpoint(env,features,checkpoint,dict(work=a.work,operation=index,
                        policy_step=steps,source_environment=str(source),policy_sha256=policy_digest,
                        entry_tolerance_m=.06,measure=measure,
                        scope='Held native physics diagnostic; actor/controller history not checkpointed; not a released handoff'))
                except Exception as error:
                    (out/f'goal_entry_{index:02d}_save_error.json').write_text(json.dumps(
                        dict(error=repr(error),checkpoint_usable=False))+'\n')
                observed=env.observe()
                errors={k:float(np.max(np.abs(observed[k]-before_save[k]))) for k in before_save}
                if max(errors.values())>1e-7:
                    raise RuntimeError('Goal-entry snapshot changed observed physical state')
                if (checkpoint/'learning_checkpoint.json').exists():
                    (checkpoint/'save_state_verification.json').write_text(json.dumps(
                        dict(errors=errors,scope='Read-only native snapshot; not full policy continuation'),indent=2)+'\n')
            support_clear=env.support_assist is None or not len(env.support_assist.snapshot()['ids'])
            release_clear='constraint_release_weights' not in raw or float(np.max(raw['constraint_release_weights']))<.01
            practical_unfold_ready=False
            if config.get('released_unfold_completion'):
                from fold_env.practical_unfold import released_unfold_ready
                practical_unfold_ready=released_unfold_ready(config['released_unfold_completion'],
                    goal.operation,index==count-1,grasp_seen,actual_grasps,holds,support_clear,release_clear,measure)
            if adaptive_release:
                release_ready=(grasp_seen and release_operation_eligible(goal.operation,config.get('flip_release_execution')) and
                    max(measure['moving_error_m'],measure['fixed_error_m'])<(unfold_tolerance or adaptive_release['goal_tolerance_m']) and
                    measure['speed_ms']<adaptive_release['paper_speed_m_s']) or practical_unfold_ready
                if release_ready and adaptive_release.get('turn_guard'):
                    from fold_env.held_chunk_execution import release_turn_ready
                    release_ready=release_turn_ready(goal,features.sampler.sample(raw['paper_positions']),
                                                    adaptive_release['turn_guard'])
                release_ready_frames=release_ready_frames+1 if release_ready else 0
            actual_palm_degrees=float(np.rad2deg(np.max(np.abs(raw['joint_positions']))))
            target_palm_degrees=float(np.rad2deg(np.max(np.abs(raw['targets'][np.r_[16:38,54:76]]))))
            palms_open=max(actual_palm_degrees,target_palm_degrees)<=(palm_tolerance if palm_tolerance is not None else 5.)
            palm_gate=palm_tolerance is None or palms_open
            motion=None;wrists_settled=True
            if wrist_history is not None:
                wrist_history.append((steps,raw['hand_transforms'][:,0].copy()))
                elapsed=(steps-wrist_history[0][0])*env.args.dt
                wrists_settled=False
                if elapsed>=motion_contract['window_seconds']-1e-9:
                    motion=wrist_motion(wrist_history[0][1],wrist_history[-1][1],elapsed)
                    wrists_settled=(max(motion['translation_m_s'])<=motion_contract['translation_m_s']
                                     and max(motion['rotation_rad_s'])<=motion_contract['rotation_rad_s'])
            # Relaxed geometric candidate gate; final acceptance requires actual
            # multi-frame visual review. No work-specific handoff branches.
            handoff_geometry_tolerance=(config['released_unfold_completion']['goal_tolerance_m']
                                        if practical_unfold_ready else .06)
            ready=observed_handoff_ready(grasp_seen,pair,support_clear,release_clear,palm_gate,
                wrists_settled,measure,handoff_geometry_tolerance,final_operation=index==count-1,
                motion_profile=config.get('intermediate_handoff_motion'))
            if demo_mode:
                # User-facing demo acceptance: approximate shape, visible
                # pinch/release and open hands. Minor settling is not a blocker.
                # Only intermediate unfolds may use the broader tolerance;
                # ordinary folds and the final state keep the common gate.
                handoff_geometry_tolerance=(demo_unfold_tolerance
                    if goal.operation=='unfold' and index<count-1 else demo_handoff_tolerance)
                ready=bool(grasp_seen and sum(actual_pair)==0 and palms_open
                           and max(measure['moving_error_m'],measure['fixed_error_m'])<handoff_geometry_tolerance)
            stable=stable+1 if ready else 0
            if steps%record_stride==0:
                hands.append(raw['hand_transforms'].copy());papers.append(raw['paper_positions'].copy());times.append(steps*env.args.dt)
                records.append(dict(step=steps,operation=index,completion=done,measure=measure,
                                    action=action.tolist(),holds=holds,actual_grasps=actual_grasps))
                if wrist_backoff is not None:
                    records[-1]['wrist_solver_scale_applied']=wrist_backoff.applied_scale
                if contact_controller is not None or clearance_controller is not None or release_tracking_controller is not None:
                    records[-1]['proposed_policy_action']=proposed_action.tolist()
                    if intended_command is not None:
                        records[-1]['intended_policy_command']=intended_command.tolist()
            if steps%200==0:
                save_preview()
                np.savez_compressed(out/'last_observation.npz',**encode())
                status=dict(step=steps,operation=index,total_operations=count,measure=measure,holds=holds,
                            practical_unfold_ready=practical_unfold_ready,
                            handoff_geometry_tolerance_m=handoff_geometry_tolerance,
                            actual_grasps=actual_grasps,
                            actual_palm_degrees=actual_palm_degrees,target_palm_degrees=target_palm_degrees,
                            palms_open=palms_open,stable_seconds=stable*env.args.dt,
                            wrist_motion=motion,wrists_settled=wrists_settled,
                            completion=done,wall_seconds=time.monotonic()-start,
                            physics_steps_per_second=steps/max(time.monotonic()-start,1e-6))
                if wrist_backoff is not None:
                    status.update(wrist_solver_scale_applied=wrist_backoff.applied_scale,
                                  wrist_solver_scale_next=wrist_backoff.scale,
                                  wrist_backoff_steps=wrist_backoff.corrected_steps)
                if contact_controller is not None:
                    status['contact_corrected_steps']=contact_controller.corrected_steps
                if clearance_controller is not None:
                    status['clearance_corrected_steps']=clearance_controller.corrected_steps
                if retreat_controller is not None:
                    status['release_retreat_corrected_steps']=retreat_controller.corrected_steps
                if release_tracking_controller is not None:
                    status.update(release_tracking_corrected_steps=release_tracking_controller.corrected_steps,
                                  release_tracking_active=sorted(release_tracking_controller.active))
                if release_contact_pause is not None:
                    status.update(release_contact_pause_steps=release_contact_pause.corrected_steps,
                                  release_contact_pause_hands=sorted(release_contact_pause.active))
                if hinge_controller is not None:
                    status['hinge_projected_steps']=hinge_controller.corrected_steps
                    status['hinge_projection_active']=hinge_controller.active
                if terminal_feedback is not None:
                    status['terminal_feedback_steps']=terminal_feedback.corrected_steps
                    status['terminal_feedback_active']=terminal_feedback.active
                    status['terminal_feedback_measure']=terminal_feedback.last_measure
                    status['terminal_release_delaying']=terminal_feedback.release_delaying
                    status['terminal_release_delay_steps']=terminal_feedback.release_delay_steps
                if separation_controller is not None:
                    status['hand_separation_corrected_steps']=separation_controller.corrected_steps
                    status['hand_separation_active']=separation_controller.active
                    status['proposed_policy_action']=proposed_action.tolist()
                    status['applied_action']=np.asarray(action).tolist()
                    status['intended_policy_command']=np.asarray(intended_command).tolist()
                if adaptive_release:
                    status['release_execution']=plan
                (out/'progress.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status),flush=True)
            if stable*env.args.dt>=hold_seconds:
                reports.append(dict(operation=index,step=steps,measure=measure,grasp_seen=grasp_seen,
                                    practical_unfold_handoff=practical_unfold_ready,
                                    geometric_tolerance_m=handoff_geometry_tolerance,
                                    actual_palm_degrees=actual_palm_degrees,target_palm_degrees=target_palm_degrees,
                                    wrist_motion=motion))
                np.savez_compressed(out/f'operation_{index:02d}_final_observation.npz',**encode())
                (out/'operation_transitions.json').write_text(json.dumps(reports,indent=2)+'\n')
                if index==count-1:completed=True;break
                index+=1;operation_start=steps;grasp_seen=False;stable=0
                release_ready_frames=0;last_plan_tick=None;practical_unfold_ready=False
                if a.save_handoffs:
                    # observe() exposes the servo's cached velocity, whereas
                    # step() returns the just-solved finite-difference velocity.
                    # Compare the same observation interface before/after save;
                    # comparing observe() to raw would falsely reject a save.
                    before_save=env.observe()
                    # These settings expire at helper.begin below anyway. A
                    # clean released boundary is also recoverable by the native
                    # checkpoint loader without carrying old goal scaffolding.
                    env.grasp_assist.config.pop('fold_panel_carry',None)
                    for state in env.grasp_assist.state.values():state.pop('fold_panel_carry_state',None)
                    if 'flip_carry' in env.grasp_assist.config:
                        env.grasp_assist.config['flip_carry'].pop('flatten_fraction',None)
                    checkpoint=out/f'handoff_{index:02d}'
                    saved_checkpoint=False
                    try:
                        from fold_env.learning_checkpoint import save_checkpoint
                        save_checkpoint(env,features,checkpoint,dict(work=a.work,next_operation=index,
                            policy_step=steps,source_environment=str(source),policy_sha256=effective['policy_sha256'],
                            dataset_sha256=manifest['dataset_sha256'],execution=str((out/'execution.json').resolve())))
                        saved_checkpoint=True
                    except Exception as error:
                        # Optional diagnostic output must not abort a valid
                        # continuous evaluation. Incomplete saves are not usable.
                        (out/f'handoff_{index:02d}_save_error.json').write_text(json.dumps(dict(
                            step=steps,error=repr(error),checkpoint_usable=False),indent=2)+'\n')
                    observed=env.observe()
                    errors={k:float(np.max(np.abs(observed[k]-before_save[k])))for k in before_save}
                    returned_errors={k:float(np.max(np.abs(env.last_obs[k]-raw[k])))for k in raw}
                    if max([*errors.values(),*returned_errors.values()])>1e-7:
                        raise RuntimeError('Checkpoint save changed observed physical state')
                    if saved_checkpoint:
                        (checkpoint/'save_state_verification.json').write_text(json.dumps(dict(
                            errors=errors,returned_observation_errors=returned_errors,
                            scope='Same-interface observations before/after save, plus unchanged last returned state; native reload still requires a separate diagnostic.'),indent=2)+'\n')
                new_friction=friction_at(index)
                if not portable and new_friction!=env.args.hand_paper_friction:
                    # libuipc uploads friction during scene initialization. Recover
                    # the exact native state at an observed release boundary to
                    # change only the scheduled coefficient, never paper geometry.
                    from fold_env.learning_checkpoint import save_checkpoint,load_environment
                    env.grasp_assist.config.pop('fold_panel_carry',None)
                    for state in env.grasp_assist.state.values():
                        state.pop('fold_panel_carry_state',None)
                    # This goal has released all attachments. Its temporary
                    # flattening setting is replaced by helper.begin below;
                    # omit it when validating the restored base scene contract.
                    if 'flip_carry' in env.grasp_assist.config:
                        env.grasp_assist.config['flip_carry'].pop('flatten_fraction',None)
                    checkpoint=out/f'contact_transition_{index:02d}'
                    save_checkpoint(env,features,checkpoint,dict(operation=index,policy_step=steps))
                    old_friction=env.args.hand_paper_friction
                    env=load_environment(checkpoint,out/f'physics_operation_{index:02d}',horizon=a.max_steps,
                                         hand_paper_friction=new_friction)
                    features=LearningEnv(env,task=task)
                    helper.env=env;helper.features=features
                    raw=env.observe()
                    effective['friction_transitions'].append(dict(operation=index,step=steps,
                        before=old_friction,after=new_friction,native_state_verified=True))
                    (out/'execution.json').write_text(json.dumps(effective,indent=2)+'\n')
                goal=helper.begin(index,raw)
                raw=env.observe()
                next_observation=encode()
                if compact_ticks and np.array_equal(obs['goal'],next_observation['goal']):
                    compact_ticks=False
                np.savez_compressed(out/f'operation_{index:02d}_initial_observation.npz',**next_observation)
                if a.save_handoffs and saved_checkpoint:
                    # No reset or RNG advancement: act() will perform its normal
                    # reset when it sees this new goal on the following step.
                    handoff_path=out/f'handoff_{index:02d}'
                    try:
                        from fold_env.policy_rng_checkpoint import write_rng_checkpoint
                        snapshot=actor.call({'_actor_control':'get_rng_state_v1'})
                        if snapshot['last_goal'] is None or np.array_equal(snapshot['last_goal'],next_observation['goal']):
                            raise ValueError('RNG-only boundary export requires an actual goal change')
                        write_rng_checkpoint(handoff_path/'actor_rng.npy',snapshot['rng_state'],
                            dict(work=a.work,next_operation=index,native_frame=int(env.world.frame()),
                                 policy_sha256=policy_digest,source_seed=a.seed,goal_reset_expected=True,
                                 source_actor_tick_before_reset=snapshot['tick'],
                                 scope='Read-only generator snapshot; source actor history remains untouched'))
                    except Exception as error:
                        (handoff_path/'actor_rng_export_error.json').write_text(json.dumps(dict(
                            error=repr(error),rng_continuation_available=False),indent=2)+'\n')
                if wrist_history is not None:
                    wrist_history.clear();wrist_history.append((steps,raw['hand_transforms'][:,0].copy()))
            # Between 10 Hz decisions the actor only converts its already
            # sampled target to velocity using the latest commanded pose.
            if compact_ticks and (steps-operation_start)%actor_contract['observation_stride']:
                obs=dict(goal=obs['goal'],goal_world_frame=obs['goal_world_frame'],
                         control_targets=np.asarray(raw['targets'],np.float32))
            else:
                obs=encode()
            if a.diagnostic_steps and steps>=a.diagnostic_steps:failure='diagnostic_step_limit';break
            if steps-operation_start>=a.max_operation_steps:failure='operation_step_budget';break
            if truncated:failure='episode_step_budget';break
    except (Exception,KeyboardInterrupt) as error:
        failure=f'stopped_by_signal_{requested_stop[0]}' if requested_stop else repr(error)
    finally:
        actor.close()
        if config.get('grasp_release_observation'):
            (out/'release_observation_events.json').write_text(json.dumps(env.grasp_assist.release_observation_events,indent=2)+'\n')
        if config.get('grasp_capture_alignment'):
            (out/'capture_alignment_events.json').write_text(json.dumps(env.grasp_assist.capture_alignment_events,indent=2)+'\n')
        if terminal_feedback is not None:
            (out/'terminal_feedback_events.json').write_text(json.dumps(terminal_feedback.events,indent=2)+'\n')
            effective['terminal_feedback_steps']=terminal_feedback.corrected_steps
        if config.get('paper_drag_mode_override'):
            (out/'paper_drag_events.json').write_text(json.dumps(env.paper_drag_events,indent=2)+'\n')
        hands.append(raw['hand_transforms'].copy());papers.append(raw['paper_positions'].copy());times.append(steps*env.args.dt)
        save_geometry()
        (out/'sampled_controls.json').write_text(json.dumps(records)+'\n')
        (out/'grasp_events.json').write_text(json.dumps(grasp_events,indent=2)+'\n')
        (out/'actual_grasp_events.json').write_text(json.dumps(actual_grasp_events,indent=2)+'\n')
        if adaptive_release:
            (out/'release_plan_events.json').write_text(json.dumps(release_plan_events,indent=2)+'\n')
        (out/'assistance_events.json').write_text(json.dumps(helper.events,indent=2)+'\n')
        if contact_controller is not None:
            (out/'contact_correction_events.json').write_text(json.dumps(contact_controller.events,indent=2)+'\n')
            effective['contact_corrected_steps']=contact_controller.corrected_steps
        if clearance_controller is not None:
            (out/'clearance_events.json').write_text(json.dumps(clearance_controller.events,indent=2)+'\n')
            effective['clearance_corrected_steps']=clearance_controller.corrected_steps
        if retreat_controller is not None:
            (out/'release_retreat_events.json').write_text(json.dumps(retreat_controller.events,indent=2)+'\n')
            effective['release_retreat_corrected_steps']=retreat_controller.corrected_steps
        if hinge_controller is not None:
            (out/'hinge_projection_events.json').write_text(json.dumps(hinge_controller.events,indent=2)+'\n')
            effective['hinge_projected_steps']=hinge_controller.corrected_steps
        if separation_controller is not None:
            (out/'hand_separation_events.json').write_text(json.dumps(separation_controller.events,indent=2)+'\n')
            effective['hand_separation_corrected_steps']=separation_controller.corrected_steps
        if flip_controller is not None:
            (out/'flip_projection_events.json').write_text(json.dumps(flip_controller.events,indent=2)+'\n')
            effective['flip_projected_steps']=flip_controller.corrected_steps
        if wrist_backoff is not None:
            (out/'wrist_solver_backoff_events.json').write_text(json.dumps(wrist_backoff.events,indent=2)+'\n')
            effective['wrist_backoff_steps']=wrist_backoff.corrected_steps
        if release_tracking_controller is not None:
            (out/'release_tracking_events.json').write_text(json.dumps(release_tracking_controller.events,indent=2)+'\n')
            effective['release_tracking_corrected_steps']=release_tracking_controller.corrected_steps
        if release_contact_pause is not None:
            (out/'release_contact_pause_events.json').write_text(json.dumps(release_contact_pause.events,indent=2)+'\n')
            effective['release_contact_pause_steps']=release_contact_pause.corrected_steps
        if env.grip_release_strength is not None:
            (out/'grip_release_strength_events.json').write_text(json.dumps(env.grip_release_strength.events,indent=2)+'\n')
        report=dict(**effective,steps=steps,completed=completed,geometry_candidate=completed and not a.diagnostic_steps,
                    success=False,visual_review='pending',failure=failure,operation_index=index,
                    operation_reports=reports,wall_seconds=time.monotonic()-start,
                    scope=('Native handoff suffix diagnostic; not a whole-work evaluation' if resume else
                           'Fresh closed-loop execution; optional hybrid robot controller declared above; no acceptance before video review'))
        if demo_mode:
            report['scope']='Simplified assisted closed-loop policy demo; not full-physics validation'
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        brief={k:report[k] for k in ('work','steps','completed','wall_seconds')}
        brief['failure']=(dict(kind=failure.get('kind'),
                               reason=failure.get('detail',{}).get('physics_failure'))
                          if isinstance(failure,dict) else failure)
        # Full solver arrays remain in report.json; avoid duplicating them in logs.
        print(json.dumps(brief),flush=True)


if __name__=='__main__':main()
