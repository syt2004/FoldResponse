"""Native physical checkpoints plus controller/history state for local debugging.

These preserve actual simulated state; they are not geometric paper resets.
Final demonstration qualification still uses a continuous run from flat paper.
"""

import json
import hashlib
import shutil
from pathlib import Path
import numpy as np


def backend_fingerprint():
    from uipc._native import pyuipc
    library=Path(pyuipc.__file__).parent/'libuipc_backend_cuda.so'
    return dict(sha256=hashlib.sha256(library.read_bytes()).hexdigest(),library=str(library))


def save_checkpoint(env,features,directory,rollout_state=None):
    from fold_env.assistance_checkpoint import snapshot_runtime
    path=Path(directory)
    path.mkdir(parents=True,exist_ok=False)
    frame=env.world.frame()
    if frame not in env.history or not env.world.dump():
        raise RuntimeError('Cannot save valid native learning state')
    source=env.c['out']/'workspace/dump'
    for file in source.rglob('*'):
        if file.is_file() and (file.name.endswith(f'.{frame}') or file.name.endswith(f'.{frame}.json')):
            dest=path/'dump'/file.relative_to(source)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(file,dest)
    arrays={f'obs/{k}':v for k,v in env.last_obs.items()}
    arrays.update(previous_paper=env.previous_paper,crease_history=features.crease.rest_angles)
    for side,_,_,_,_,_,control,*_ in env.hands:
        arrays.update({f'control/{side}/{k}':v for k,v in control.items()})
    for number,targets in env.history.items():
        for side,(w,q) in targets.items():
            arrays[f'target/{number}/{side}/wrist']=w
            arrays[f'target/{number}/{side}/joints']=q
    np.savez_compressed(path/'host_state.npz',**arrays)
    metadata=dict(frame=frame,args=vars(env.args),backend=backend_fingerprint(),workspace_bounds=None if env.workspace_bounds is None else env.workspace_bounds.tolist(),
                  action_scale=env.action_scale.tolist(),target_frames=sorted(env.history),
                  support_assist_state=None if env.support_assist is None else env.support_assist.snapshot(),
                  constraint_release_state=None if env.constraint_release is None else env.constraint_release.snapshot(),
                  grip_release_strength_state=None if env.grip_release_strength is None else env.grip_release_strength.snapshot(),
                  hand_contact_cache=env.last_hand_contacts,
                  release_drag_pending=getattr(env,'release_drag_pending',False),
                  capture_drag_transition=(dict(config=env.capture_drag_transition.config,
                      state=env.capture_drag_transition.snapshot()) if env.capture_drag_transition is not None else None),
                  grasp_assist_state=None if env.grasp_assist is None else env.grasp_assist.snapshot(),
                  grasp_assist_config=None if env.grasp_assist is None else env.grasp_assist.config,
                  grasp_assist_runtime=snapshot_runtime(env.grasp_assist),
                  rollout_state=rollout_state or {},scope='Native diagnostic continuation, not a new initial-state demonstration')
    (path/'learning_checkpoint.json').write_text(json.dumps(metadata,indent=2)+'\n')


def increased_iteration_budget(original, requested):
    """Allow extra solver work, never fewer iterations or changed tolerances."""
    if type(requested) is not int or requested < original or requested <= 0:
        raise ValueError('Diagnostic Newton iteration cap must be an integer at least the source cap')
    return requested


def load_environment(directory,output,frame_skip=1,horizon=10000,ki=None,compare_native_servo=False,kp=None,kd=None,left_kp=None,left_kd=None,native_servo_effort_only=None,grasp_assist_frame=None,grasp_assist_contact_mode=None,support_assist=None,velocity_tol=None,paper_assist_stiffness=None,assist_release_seconds=None,paper_drag_rate=None,paper_drag_mode=None,flip_carry_assist=None,hand_proxy_affine_stiffness=None,hand_paper_friction=None,max_newton_iterations=None,affine_rate_tol=None,reconstruct_policy_assistance=False,hand_paper_resistance=None,preserve_grip_release_strength=None,diagnostic_dt=None,collision_method=None):
    from fold_env.interactive import HandPaperEnv
    from scripts.validate_uipc_hand_joints import main
    path=Path(directory)
    metadata=json.loads((path/'learning_checkpoint.json').read_text())
    from fold_env.hand_control import NATIVE_SERVO_VERSION
    if metadata['args'].get('native_servo') and metadata['args'].get('native_servo_version') != NATIVE_SERVO_VERSION and not compare_native_servo:
        raise RuntimeError('Native servo version differs; execute a fresh scene with the current controller')
    if compare_native_servo and not metadata['args'].get('native_servo'):
        raise ValueError('Servo-gain comparison requires an existing native-servo scene')
    if metadata.get('backend',{}).get('sha256') != backend_fingerprint()['sha256']:
        raise RuntimeError('Checkpoint backend differs or is unrecorded; rerun from flat with the current physics')
    with np.load(path/'host_state.npz') as archive:
        arrays={k:archive[k].copy() for k in archive.files}
    arguments=metadata['args'] | dict(output_dir=str(output),resume_from=None,stop_after=None,
                                    interaction_smoke=False,interaction_recovery_smoke=False)
    if collision_method is not None:
        if collision_method not in ('info_stackless_bvh', 'info_stackless_bvh_v0',
                                     'stackless_bvh', 'linear_bvh'):
            raise ValueError('Unsupported collision candidate search')
        arguments['collision_method'] = collision_method
    if diagnostic_dt is not None:
        if not np.isfinite(diagnostic_dt) or not 0.005 <= diagnostic_dt <= 0.02:
            raise ValueError('Timestep comparison is restricted to 5..20 milliseconds')
        arguments['dt'] = float(diagnostic_dt)
        duration = metadata['args']['steps']*metadata['args']['dt']
        arguments['steps'] = round(duration/diagnostic_dt)
        if abs(arguments['steps']*diagnostic_dt-duration) > 1e-10:
            raise ValueError('Diagnostic timestep must divide the scene initialization duration')
        # Keep the observed physical velocity at the transition. This host
        # differencing buffer is not the native solver's saved position state.
        # Native q, q_prev and q_v remain exactly those in the source dump.
        arrays['previous_paper'] = (arrays['obs/paper_positions']
                                   - arrays['obs/paper_velocity']*diagnostic_dt)
    if preserve_grip_release_strength is not None:
        if type(preserve_grip_release_strength) is not bool:
            raise ValueError('Grip release strength setting must be boolean')
        arguments['preserve_grip_release_strength']=preserve_grip_release_strength
    if max_newton_iterations is not None:
        arguments['max_newton_iterations']=increased_iteration_budget(
            metadata['args']['max_newton_iterations'],max_newton_iterations)
    if affine_rate_tol is not None:
        if not np.isfinite(affine_rate_tol) or not 0 < affine_rate_tol <= .2:
            raise ValueError('Diagnostic affine-rate tolerance must be finite and in (0, .2]')
        arguments['affine_rate_tol'] = float(affine_rate_tol)
    if hand_proxy_affine_stiffness is not None:
        if not np.isfinite(hand_proxy_affine_stiffness) or hand_proxy_affine_stiffness <= 0:
            raise ValueError('Diagnostic proxy stiffness must be finite and positive')
        arguments['hand_proxy_affine_stiffness'] = float(hand_proxy_affine_stiffness)
    if hand_paper_friction is not None:
        if (not np.isfinite(hand_paper_friction) or hand_paper_friction < 0
                or arguments.get('grasp_assist_contact_mode','full')!='full'
                or grasp_assist_contact_mode not in (None,'full')):
            raise ValueError('Friction comparison requires full normal contacts and a finite nonnegative coefficient')
        arguments['hand_paper_friction']=float(hand_paper_friction)
    if hand_paper_resistance is not None:
        if (not np.isfinite(hand_paper_resistance) or not 1e6 <= hand_paper_resistance <= 1e8
                or arguments.get('grasp_assist_contact_mode','full') != 'full'
                or grasp_assist_contact_mode not in (None,'full')):
            raise ValueError('Normal-contact diagnostic requires full contacts and resistance1e6..1e8')
        arguments['hand_paper_resistance']=float(hand_paper_resistance)
    if compare_native_servo or not arguments.get('native_servo', False):
        arguments['native_servo_version'] = NATIVE_SERVO_VERSION
    if native_servo_effort_only is not None:
        arguments['native_servo_effort_only'] = bool(native_servo_effort_only)
    if grasp_assist_frame is not None:
        if not arguments.get('grasp_assist'):
            raise ValueError('Attachment frame comparison requires an assisted scene')
        arguments['grasp_assist_frame'] = grasp_assist_frame
    if grasp_assist_contact_mode is not None:
        if not arguments.get('grasp_assist'):
            raise ValueError('Virtual contact comparison requires an assisted scene')
        arguments['grasp_assist_contact_mode'] = grasp_assist_contact_mode
    if flip_carry_assist is not None:
        if not arguments.get('grasp_assist'):
            raise ValueError('Flip carrier comparison requires an assisted scene')
        arguments['flip_carry_assist'] = bool(flip_carry_assist)
    if support_assist is not None:
        if not arguments.get('grasp_assist'):
            raise ValueError('Support comparison requires an assisted scene')
        arguments['support_assist'] = bool(support_assist)
    if assist_release_seconds is not None:
        if not arguments.get('grasp_assist'):
            raise ValueError('Soft release comparison requires an assisted scene')
        arguments['assist_release_seconds'] = float(assist_release_seconds)
    if paper_drag_mode is not None:
        arguments['paper_drag_mode'] = paper_drag_mode
    if paper_drag_rate is not None:
        if not arguments.get('grasp_assist'):
            raise ValueError('Paper drag comparison requires an assisted scene')
        arguments['paper_drag_rate'] = float(paper_drag_rate)
    if velocity_tol is not None:
        if not np.isfinite(velocity_tol) or velocity_tol <= 0:
            raise ValueError('Newton tolerance must be finite and positive')
        arguments['velocity_tol'] = float(velocity_tol)
    if paper_assist_stiffness is not None:
        if not arguments.get('grasp_assist') or not np.isfinite(paper_assist_stiffness) or paper_assist_stiffness <= 0:
            raise ValueError('Positive stiffness and an assisted scene are required')
        arguments['paper_assist_stiffness'] = float(paper_assist_stiffness)
    if ki is not None:
        if not np.isfinite(ki) or ki<0:
            raise ValueError('Integral gain must be finite and nonnegative')
        arguments['ki']=float(ki)
    for key,value in dict(kp=kp,kd=kd,left_kp=left_kp,left_kd=left_kd).items():
        if value is not None:
            if not np.isfinite(value) or value<=0:
                raise ValueError('Diagnostic PD gains must be finite and positive')
            arguments[key]=float(value)
    from fold_env.cli_args import configuration_argv
    argv=configuration_argv(arguments)
    def factory(context):
        world=context['world']
        shutil.copytree(path/'dump',context['out']/'workspace/dump',dirs_exist_ok=True)
        print(f"[native-resume] restoring frame {metadata['frame']}", flush=True)
        if not world.recover(metadata['frame']):
            raise RuntimeError('Native learning checkpoint recovery failed')
        print('[native-resume] restored; retrieving', flush=True)
        world.retrieve()
        print('[native-resume] retrieved', flush=True)
        for side,_,_,_,_,_,control,*_ in context['hands']:
            for key in control:
                saved=f'control/{side}/{key}'
                if saved not in arrays and key=='integral_torque' and not metadata['args'].get('ki',0.):
                    # Explicit diagnostic controller change starts its added
                    # integrator at zero; physical state is untouched.
                    continue
                control[key]=arrays[saved].copy()
        context['start_frame']=metadata['frame']
        context['resume']=dict(paper_states=[arrays['previous_paper'],arrays['obs/paper_positions']],
                               crease_history=arrays['crease_history'])
        print('[native-resume] constructing environment', flush=True)
        env=HandPaperEnv(context,frame_skip,horizon,metadata['workspace_bounds'],metadata['action_scale'])
        env.release_drag_pending=bool(metadata.get('release_drag_pending',False))
        env.initial_release_drag_pending=env.release_drag_pending
        if metadata.get('capture_drag_transition'):
            saved_drag=metadata['capture_drag_transition']
            env.configure_capture_drag(saved_drag['config'],saved_drag['state'])
        print('[native-resume] environment constructed', flush=True)
        if env.grasp_assist is not None and metadata.get('grasp_assist_config') is not None:
            expected = dict(metadata['grasp_assist_config'])
            if preserve_grip_release_strength is True:
                from fold_env.release_continuity import GRIP_STRENGTH_CONTINUITY_V1
                expected['grip_release_strength']=GRIP_STRENGTH_CONTINUITY_V1
            elif preserve_grip_release_strength is False:
                expected.pop('grip_release_strength',None)
            from fold_env.assistance_checkpoint import restore_runtime, reconstruct_policy_runtime
            runtime=metadata.get('grasp_assist_runtime')
            if reconstruct_policy_assistance and runtime is None:
                runtime=reconstruct_policy_runtime(path,metadata,context['paper_rest'])
            restore_runtime(env.grasp_assist,runtime,expected,len(context['paper_rest']))
            if flip_carry_assist is True:
                from fold_env.grasp_assist import FLIP_CARRY_CONFIG
                expected['flip_carry'] = dict(FLIP_CARRY_CONFIG)
            elif flip_carry_assist is False:
                expected.pop('flip_carry',None)
            expected.setdefault('contact_mode', 'full')
            if paper_drag_mode is not None or paper_drag_rate is not None:
                expected.pop('paper_drag_mode', None)
                expected.pop('paper_drag_rate_s', None)
                if env.args.paper_drag_rate:
                    expected['paper_drag_rate_s'] = env.args.paper_drag_rate
                    if env.args.paper_drag_mode != 'always':
                        expected['paper_drag_mode'] = env.args.paper_drag_mode
            if assist_release_seconds is not None:
                if assist_release_seconds:
                    expected['constraint_release'] = env.constraint_release.config
                else:
                    expected.pop('constraint_release', None)
            if paper_assist_stiffness is not None:
                expected.update(strength_ratio=None, stiffness_npm=paper_assist_stiffness, normalization='native_mass_dt_v1')
            if support_assist is True:
                expected['support_fixture'] = env.support_assist.config
            elif support_assist is False:
                expected.pop('support_fixture', None)
            saved_selection=expected.get('support_fixture',{}).get('fixed_vertex_selection')
            if saved_selection is not None:
                if saved_selection!='reference_fixed_material_filter_v1' or env.support_assist is None:
                    raise ValueError('Unknown checkpoint fixed-material selection')
                env.support_assist.config['fixed_vertex_selection']=saved_selection
            if grasp_assist_contact_mode is not None:
                expected['contact_mode'] = grasp_assist_contact_mode
            if grasp_assist_frame is not None:
                expected['attachment_frame'] = grasp_assist_frame
            # This observed-release mode is assigned by the policy executor,
            # rather than scene CLI args. Restore the exact recorded supported
            # value before the full contract equality check, just like the
            # saved fixed-material selection above; never drop the check.
            if expected.get('release_observation') is not None:
                from fold_env.grasp_assist import OBSERVED_RELEASE_V1
                if expected['release_observation'] != OBSERVED_RELEASE_V1:
                    raise ValueError('Unknown checkpoint grasp release observation')
                env.grasp_assist.config['release_observation']=expected['release_observation']
            if expected.get('capture_alignment') is not None:
                from fold_env.grasp_assist import OBSERVED_CAPTURE_ALIGNMENT_V1
                if expected['capture_alignment']!=OBSERVED_CAPTURE_ALIGNMENT_V1:
                    raise ValueError('Unknown checkpoint grasp capture alignment')
                env.grasp_assist.config['capture_alignment']=expected['capture_alignment']
            # Rejection envelopes do not alter the native constitutive model.
            # Restore only explicitly supported saved values before comparing
            # the full assistance contract; unknown configurations still fail.
            saved_profile=expected.get('scored_paper',{})
            allowed_envelopes={
                'strain_envelope':{'paper_area_2pct_v1','paper_area_2pct_diagnostic_v1','paper_area_5pct_v1','compliant_sheet_5pct','compliant_sheet_10pct'},
                'fine_mesh_envelope':{'demo_submillimeter_v1','demo_millimeter_v1','demo_two_millimeter_v1','demo_five_millimeter_v1'},
            }
            for key,allowed in allowed_envelopes.items():
                if key in saved_profile:
                    if saved_profile[key] not in allowed:
                        raise ValueError('Unknown checkpoint paper acceptance envelope')
                    env.grasp_assist.config['scored_paper'][key]=saved_profile[key]
            if env.grasp_assist.config != expected:
                raise ValueError('Grasp assistance configuration changed since checkpoint')
        env.initial_target_history={number:{side:(arrays[f'target/{number}/{side}/wrist'],
                                                  arrays[f'target/{number}/{side}/joints'])
                                            for side in ('left','right')}
                                    for number in metadata['target_frames']}
        env.initial_targets=env.initial_target_history[metadata['frame']]
        env.initial_support_state=metadata.get('support_assist_state')
        env.initial_constraint_release=metadata.get('constraint_release_state')
        env.initial_grip_release_strength_state=metadata.get('grip_release_strength_state')
        env.initial_contact_cache=metadata.get('hand_contact_cache', dict(left=0, right=0))
        env.initial_assist_state=metadata.get('grasp_assist_state')
        if (grasp_assist_frame is not None
                and grasp_assist_frame != metadata['args'].get('grasp_assist_frame', 'wrist')):
            # Explicit diagnostic comparison: preserve physical state and
            # selected material, rebase offsets without snapping paper.
            for hi, (side, hand) in enumerate(env.grasp_assist.kinematics.items()):
                state = env.initial_assist_state[side]
                if not state['ids']:
                    continue
                body = (hand.meta['root_body'] if grasp_assist_frame == 'wrist'
                        else env.grasp_assist.markers[side][0][0])
                transform = arrays['obs/hand_transforms'][hi, body]
                paper = arrays['obs/paper_positions'][state['ids']]
                state['local'] = np.linalg.solve(transform, np.c_[paper, np.ones(len(paper))].T).T[:, :3].tolist()
        env.initial_joint_velocity=arrays['obs/joint_velocity'].copy()
        print('[native-resume] resetting restored environment', flush=True)
        obs,_=env.reset()
        print('[native-resume] reset finished', flush=True)
        errors={key:float(abs(obs[key]-arrays['obs/'+key]).max()) for key in obs
                if not ((key=='support_assist' and support_assist is True and 'obs/'+key not in arrays)
                        or (key.startswith('constraint_release_') and assist_release_seconds is not None and 'obs/'+key not in arrays))}
        if max(errors.values())>1e-7:
            raise RuntimeError(f'Recovered observation differs from saved state: {errors}')
        env.checkpoint_metadata=metadata
        if diagnostic_dt is not None:
            env.diagnostic_timestep = dict(source_dt=metadata['args']['dt'], dt=diagnostic_dt,
                scope='Changed integration timestep for a local diagnostic; not equivalent policy continuation')
        if hand_paper_friction is not None or hand_paper_resistance is not None:
            from uipc import view,builtin
            paper_id=int(np.asarray(view(context['paper_slot'].geometry().meta().find(
                builtin.contact_element_id))).reshape(-1)[0])
            table=context['scene'].contact_tabular();pairs=[]
            for contact in context['all_hand_contacts']:
                model=table.at(paper_id,contact.id())
                pair=dict(hand_body=contact.name(),friction=model.friction_rate(),
                          normal_resistance=model.resistance(),normal_enabled=model.is_enabled())
                if (not pair['normal_enabled'] or pair['normal_resistance']!=arguments.get('hand_paper_resistance',1e8)
                        or pair['friction']!=arguments['hand_paper_friction']):
                    raise RuntimeError('Native contact table differs from requested contact comparison')
                pairs.append(pair)
            env.diagnostic_hand_paper_contacts=pairs
        if hand_proxy_affine_stiffness is not None:
            from uipc import view
            root=Path(__file__).resolve().parents[1]
            values=[]
            for side,slots,*_ in context['hands']:
                bodies=json.loads((root/'outputs/validation/sharpa_dynamics'/f'{side}.json').read_text())['bodies']
                for body,slot in zip(bodies,slots,strict=True):
                    actual=float(np.asarray(view(slot.geometry().instances().find('kappa'))).reshape(-1)[0])
                    expected=(hand_proxy_affine_stiffness if body['meshless_proxy']
                              else arguments.get('hand_affine_stiffness',1e8))
                    if actual!=expected:
                        raise RuntimeError('Recovered hand constitution stiffness differs from diagnostic configuration')
                    values.append(dict(side=side,body=body['name'],meshless_proxy=body['meshless_proxy'],kappa=actual))
            env.diagnostic_hand_stiffness=values
        return env
    return main(argv,environment_factory=factory)
