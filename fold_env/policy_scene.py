"""Goal-only environment assistance for learned-policy execution.

Uses declared simulation fixtures, not robot demonstration trajectories. All
moving-panel assistance is activated by observed physical capture, with targets
driven by actual wrist movement. No teacher motion/controller is instantiated.
"""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def reference_geometry(task,index,goal,query_uv):
    from fold_env.reference_material_targets import aligned_material_targets, aligned_fixed_vertices
    from fold_env.pureland_reference import geometry
    base=ROOT/'outputs/tasks/pureland27_v1'
    protocol=json.loads((base/'protocol.json').read_text())
    entry=protocol['works'][task.metadata['task']]
    source=ROOT/entry['rows']
    if hashlib.sha256(source.read_bytes()).hexdigest()!=entry['sha256']:
        raise ValueError('Goal reference changed')
    rows=json.loads(source.read_text());step=task.metadata['operations'][index]['tutorial_step']
    after=geometry(rows[step-1]);before=geometry(rows[step-2])
    target,_=aligned_material_targets(after,task.sample_uv,goal.target_positions,query_uv)
    fixed=aligned_fixed_vertices(before,after,task.sample_uv,goal.target_positions,
                                 goal.fixed,goal.moving,query_uv)
    return target,fixed


def apply_goal_plan(goal, actual, plan, index):
    """A whole-sheet flip rotates the current shape; it does not refold it."""
    choice=(plan or {}).get('operations',{}).get(str(index),{})
    if not choice.get('flip_observed_shape_goal'):return goal
    if goal.operation!='flip':raise ValueError('Observed-shape goal requires a whole-sheet flip')
    from dataclasses import replace
    actual=np.asarray(actual);center=actual.mean(0);target_center=goal.target_positions.mean(0)
    u,singular,vh=np.linalg.svd((actual-center).T@(goal.target_positions-target_center))
    if singular[1]<1e-12:raise ValueError('Observed flip orientation is underdetermined')
    rotation=u@np.diag([1.,1.,np.linalg.det(u@vh)])@vh
    return replace(goal,target_positions=(actual-center)@rotation+target_center)


class PolicyAssistance:
    def __init__(self,env,features,task,metadata,development=False,capture_hold_seconds=.1,
                 capture_from_attachments=False,fold_assistance_profile=None,bimanual_fold=False):
        self.env,self.features,self.task=env,features,task
        self.assistance=metadata.get('operation_assistance',{})
        self.choices=metadata.get('goal_geometry', (metadata.get('teacher_fold_grip_plan') or {}).get('operations', {}))
        self.development=development
        if not np.isfinite(capture_hold_seconds) or not 0<capture_hold_seconds<=5:
            raise ValueError('Invalid observed capture hold interval')
        self.capture_hold_seconds=float(capture_hold_seconds)
        self.capture_from_attachments=bool(capture_from_attachments)
        if fold_assistance_profile not in (None,'goal_reference_hinge_v1'):
            raise ValueError('Unknown common fold assistance profile')
        self.fold_assistance_profile=fold_assistance_profile
        self.bimanual_fold=bool(bimanual_fold)
        self.events=[]

    def begin(self,index,raw):
        env,task=self.env,self.task
        self.index=index;self.panel_active=False;self.capture_frames=0
        env.grasp_assist.config.pop('fold_panel_carry',None)
        for state in env.grasp_assist.state.values():state.pop('fold_panel_carry_state',None)
        actual=self.features.sampler.sample(raw['paper_positions'])
        self.goal=task.goal(index,actual)
        # Only this geometry convention is read; robot grasp/trajectory choices
        # from the source teacher are deliberately not applied to policy actions.
        choice=self.choices.get(str(index),{})
        if choice.get('flip_observed_shape_goal'):
            self.goal=apply_goal_plan(self.goal,actual,{'operations':{str(index):{'flip_observed_shape_goal':True}}},index)
        env.set_assist_goal(self.goal,task.sample_uv)
        self.choice=dict(choice)
        common_fold=self.fold_assistance_profile=='goal_reference_hinge_v1' and self.goal.operation in ('fold','unfold')
        if common_fold:
            # The same declared soft mechanics for training and unseen works.
            # Geometry comes from the current goal; no robot grasp plan is used.
            self.choice.update(panel_hinge=True,panel_reference_shape=True,
                               panel_global_reference=True,panel_strength_scale=.2)
        self.panel_pending=(index in self.assistance.get('single_panel_operations',[]) or self.development or common_fold) and self.goal.operation in ('fold','unfold')
        self.reference_target,self.fixed=None,None
        if self.panel_pending or index in self.assistance.get('reference_fixed_operations',[]):
            self.reference_target,self.fixed=reference_geometry(task,index,self.goal,env.c['paper_rest'][:,[0,2]])
        if common_fold or index in self.assistance.get('reference_fixed_operations',[]):
            env.support_assist.configure(self.goal,task.sample_uv,fixed_vertex_mask=self.fixed)
        if 'flip_carry' in env.grasp_assist.config:
            env.grasp_assist.config['flip_carry'].pop('flatten_fraction',None)
            if choice.get('flip_flatten_fraction'):
                env.grasp_assist.config['flip_carry']['flatten_fraction']=choice['flip_flatten_fraction']
        if choice.get('flip_pregrasp_support'):
            owner=next(iter(env.grasp_assist.state.values()))
            owner['flip_pregrasp_support']=raw['paper_positions'].copy().tolist()
        return self.goal

    def update(self,raw):
        env=self.env
        # Legacy profiles counted native surface touches as hold availability.
        # New profiles require an acquired grasp; touching is not a pinch.
        holds=env.grasp_assist.counts() if self.capture_from_attachments else env.grasp_holds()
        captured=holds['right']>0 and (holds['left']==0 or self.bimanual_fold)
        mode='both' if holds['left']>0 else 'right'
        if getattr(self,'capture_mode',None)!=mode:self.capture_frames=0
        self.capture_mode=mode
        self.capture_frames=self.capture_frames+1 if captured else 0
        if not self.panel_pending or self.panel_active or self.capture_frames*env.args.dt<self.capture_hold_seconds:
            return
        env.grasp_assist.configure_fold_panel_carry(env.c['paper_rest'],self.goal,self.task.sample_uv,
            moving_vertex_mask=~self.fixed,single_side=None if mode=='both' else 'right')
        cfg=env.grasp_assist.config['fold_panel_carry']
        cfg['activation']='observed_bimanual_grasp_stable_interval' if mode=='both' else 'observed_single_grasp_stable_interval'
        cfg['capture_stable_seconds']=self.capture_hold_seconds
        cfg['capture_signal']='assisted_attachment' if self.capture_from_attachments else 'legacy_contact_or_attachment'
        cfg['assistance_profile']=self.fold_assistance_profile or 'source_operation_profile'
        cfg['strength_scale']=self.choice.get('panel_strength_scale',1.)
        if self.choice.get('panel_hinge'):
            from fold_env.tasks import MaterialSampler
            weights=np.linspace(.001,.999,17)[:,None]
            crease_uv=(1-weights)*self.goal.crease_uv[0]+weights*self.goal.crease_uv[1]
            crease=MaterialSampler(env.c['paper_rest'],env.c['paper_faces'],crease_uv).sample(raw['paper_positions'])
            center=crease.mean(0);_,_,vh=np.linalg.svd(crease-center);axis=vh[0]
            if axis@self.goal.basis[:,2]<0:axis=-axis
            origin=center+axis*((self.goal.origin-center)@axis)
            cfg.update(constraint_frame='observed_crease_hinge_v1',hinge_origin=origin.tolist(),hinge_axis=axis.tolist())
        if self.choice.get('panel_reference_shape'):
            cfg.update(reference_end_positions=self.reference_target.tolist(),reference_turn_angle_rad=float(self.goal.angle_rad),
                       reference_shape_scope='Declared soft assistance driven by actual grasp/wrist rotation')
        if self.choice.get('panel_global_reference'):
            cfg['reference_moving_mask']=(~self.fixed).tolist()
            cfg['selection']='explicit_global_reference_soft_scaffold_v1'
            env.grasp_assist.panel_carry_allowed=np.ones(len(self.fixed),bool)
        self.panel_active=True
        self.events.append(dict(frame=int(env.world.frame()),operation=self.index,event='panel_capture',config=copy.deepcopy(cfg)))
