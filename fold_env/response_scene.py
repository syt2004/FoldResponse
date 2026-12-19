"""CPU fast-executor branch points. No native world or demonstrations at inference."""
from collections import deque
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation

from fold_env.bcrnn import command_velocity, transform_commands
from fold_env.command_timing import waypoint_duration
from fold_env.constraint_release import ConstraintRelease
from fold_env.diffusion_data import canonical_observation
from fold_env.grasp_assist import GraspAssist
from fold_env.hand_kinematics import HandKinematics
from fold_env.kinematic_demo import KinematicDemoEnv, DemoClock
from fold_env.learning_env import LearningEnv
from fold_env.multitask_data import augment_observation
from fold_env.origami_task import OrigamiTask
from fold_env.policy_scene import PolicyAssistance
from fold_env.policy_control import bounded_policy_action
from fold_env.policy_contact_control import ContactCorrection
from fold_env.policy_clearance import OpenHandClearance
from fold_env.policy_hand_separation import OpenHandSeparation
from fold_env.policy_hinge_projection import HingeWristProjection
from fold_env.policy_flip_projection import FlipWristProjection
from fold_env.policy_fold_feedback import TerminalFoldFeedback
from fold_env.support_assist import SupportAssist

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT/'outputs/training/shared_diffusion_wrist_anchor_v1/frozen_inference_222594/candidate_fast_demo_50hz_model70_turnguard50_runtime.json'
CACHE = ROOT/'outputs/datasets/pureland27_dp_cache_v1'
OUTPUT = ROOT/'outputs/fold_response_v1'
SIDES = ('left','right')
OFFSETS = [-20,-10,-2,-1,0]


class BranchHand(HandKinematics):
    """Batch the independent joint rotations before traversing the same FK tree."""
    def fk(self, angles, base):
        rotations = Rotation.from_rotvec(np.asarray(self.axes)*np.asarray(angles)[:,None]).as_matrix()
        local = np.asarray(self.relative).copy()
        local[:,:3,:3] = local[:,:3,:3] @ rotations
        poses = np.empty_like(self.rest)
        root = self.meta['root_body']
        poses[root] = base @ self.rest[root]
        for j,tf in zip(self.joints,local,strict=True):
            poses[j['child']] = poses[j['parent']] @ tf
        return poses


@lru_cache(maxsize=1)
def hands():
    return {s: BranchHand(ROOT/'outputs/validation/sharpa_dynamics'/s) for s in SIDES}


def local_obs(obs):
    values = canonical_observation(obs)
    return np.concatenate([values[k] for k in sorted(values)]).astype(np.float32)


def fast_environment(meta, rest, faces, initial_paper, initial_targets, cfg, *, kinematics=None):
    # Only state consumed by KinematicDemoEnv.step. Never construct fake native slots.
    if kinematics is None:
        kinematics = hands()
    e = object.__new__(KinematicDemoEnv)
    dt = cfg['demo_dt']
    e.args = SimpleNamespace(dt=dt, assist_material_selection='material_selection' in meta['grasp_assist'])
    e.c = dict(paper_rest=rest, paper_faces=faces, support_height=-.00007, resume=None)
    e.world = DemoClock(0)
    e.steps, e.horizon, e.done = 0, 10000000, False
    e.last_hand_contacts = {'left':0,'right':0}
    e.action_scale = np.asarray(meta['action_scale'])
    e.workspace_bounds = None if meta['workspace_bounds'] is None else np.asarray(meta['workspace_bounds'])
    e.hands = [(s,None,None,None,k.lower,k.upper) for s,k in kinematics.items()]
    e.hand_floor_vertices = {s:[k.data[f'body{i}_vertices'] for i in range(len(k.rest))]
                             for s,k in kinematics.items()}
    profile = deepcopy(meta['grasp_assist'])
    e.grasp_assist = GraspAssist(kinematics, frame=profile['attachment_frame'])
    e.grasp_assist.config = profile
    for key in ('release_observation','capture_alignment'):
        if cfg.get('grasp_'+key):
            profile[key] = cfg['grasp_'+key]
    e.support_assist = SupportAssist(rest, profile['support_fixture']['max_vertices'])
    e.constraint_release = ConstraintRelease(len(rest),profile['constraint_release']['seconds'],dt)
    e.observers = []
    x = np.asarray(initial_targets,dtype=float).reshape(2,38)
    e.history = {0:{s:(a[:16].reshape(4,4).copy(),a[16:].copy()) for s,a in zip(SIDES,x)}}
    e.last_obs = dict(paper_positions=initial_paper.copy(),paper_velocity=np.zeros_like(initial_paper),
        hand_transforms=np.array([k.fk(a[16:],a[:16].reshape(4,4)) for a,k in zip(x,kinematics.values())]),
        joint_positions=x[:,16:].copy(),joint_velocity=np.zeros((2,22)),targets=x.flatten(),
        grasp_assist=e.grasp_assist.features(),support_assist=e.support_assist.features(),
        constraint_release_weights=e.constraint_release.weights.copy(),
        constraint_release_targets=e.constraint_release.targets.copy())
    return e


class ResponseScene:
    """One operation. Fork at decision boundaries, including all controller memories."""
    def __init__(self,meta,task,index,rest,faces,paper,targets,cfg,development=False):
        self.cfg, self.task, self.index = cfg, task, index
        env = self.env = fast_environment(meta,rest,faces,paper,targets,cfg)
        self.features = LearningEnv(env,task=task)
        # Replace LearningEnv's closure with a bound callback so deepcopy binds to the fork.
        env.observers = [self.observe_crease]
        self.helper = PolicyAssistance(env,self.features,task,meta,development,
            cfg['panel_capture_stable_seconds'],True,cfg['fold_assistance_profile'],bool(cfg['bimanual_fold_assistance']))
        self.goal = self.helper.begin(index, env.last_obs)
        self.frame = np.eye(4)
        self.frame[:3,:3], self.frame[:3,3] = self.goal.basis,self.goal.origin
        self.dt = cfg['demo_dt']
        self.stride = round(.1/self.dt)
        self.history = deque(maxlen=21)
        self.previous = np.zeros(56)
        self.deadline = 0
        self.command = None
        self.set_controllers()
        self.history.append(local_obs(self.observation()))

    def set_controllers(self):
        e,cfg = self.env,self.cfg
        scale, limits, dt = e.action_scale,cfg['deployment_limits'],self.dt
        c = cfg['contact_correction']
        cal = json.loads((ROOT/c['calibration']).read_text())
        self.contact = ContactCorrection(c,cal,e.grasp_assist.markers,scale,dt,limits,kinematics=hands())
        self.clearance = OpenHandClearance(e.hand_floor_vertices,scale,cfg['open_hand_clearance'])
        self.separation = OpenHandSeparation(e.hand_floor_vertices,scale,limits,cfg['open_hand_separation'])
        self.hinge = HingeWristProjection(scale,dt,limits,cal,c['pose_tolerance_degrees'],
                                          cfg.get('near_goal_hinge_release'),True,bimanual=True)
        self.flip = FlipWristProjection(scale,dt,limits,cal,c['pose_tolerance_degrees'])
        self.terminal = TerminalFoldFeedback(scale,dt,limits,cfg['terminal_fold_feedback'])

    def observe_crease(self,raw):
        self.features.crease.update(raw['paper_positions'])

    def fork(self):
        # Static meshes, task geometry and hand assets are read only.
        immutable = [self.cfg, self.task, self.env.c, self.env.hand_floor_vertices,
                     self.features.sampler, self.features.encoder, hands(), self.goal]
        return deepcopy(self,{id(x):x for x in immutable})

    def observation(self):
        obs = self.features.encoder.encode(self.env.last_obs,self.goal,self.features.crease.features())
        return augment_observation(obs,self.goal,self.task.sample_uv,
            self.env.grasp_assist.config['scored_paper']['segments'],
            [0.,0.,float(self.index==len(self.task.metadata['operations'])-1),1.,1.],max_pattern_segments=64)

    def state(self):
        return np.stack([self.history[max(0,len(self.history)-1+i)] for i in OFFSETS])

    def measure(self):
        p = self.env.last_obs
        sample = self.features.sampler.sample
        return self.goal.measure(sample(p['paper_positions']),sample(p['paper_velocity']))

    def apply(self,a,intended):
        e,idx = self.env,self.index
        step, raw = e.steps,e.last_obs
        caps = e.grasp_assist.counts()
        kind = self.goal.operation
        panel = e.grasp_assist.config.get('fold_panel_carry',{})
        measure = self.measure() if kind!='flip' else None
        a = self.contact.apply(a,raw,caps,e.grasp_assist.capture_allowed,idx,step,
            intended_command=intended,fold_measure=measure,operation_kind=kind)
        a = self.clearance.apply(a,raw,caps,step,intended)
        # No native collision contacts in this mode. Contact-only pause and lead guards are inert.
        a = self.hinge.apply(a,raw,caps,panel,intended,idx,step)
        a = self.terminal.apply(a,raw,caps,panel,self.goal,
            self.features.sampler.sample(raw['paper_positions']),self.hinge.active,idx,step)
        a = self.flip.apply(a,raw,caps,intended,kind,idx,step)
        a = self.separation.apply(a,raw,caps,intended,step)
        e.step(a)
        if e.steps%self.stride==0:
            self.history.append(local_obs(self.observation()))
        return a

    def advance(self,local):
        """Execute one command using the same velocity and timing envelope as DiffusionActor."""
        e = self.env
        target = transform_commands(local,self.frame,True)
        self.command = target
        duration = waypoint_duration(e.last_obs['targets'],target,e.action_scale,self.dt,
                                     self.stride,self.cfg['deployment_limits'],self.cfg['command_timing'])
        self.deadline = e.steps+duration['steps']
        actions,contacts = [],[]
        while e.steps<self.deadline:
            self.helper.update(e.last_obs)
            a = command_velocity(e.last_obs['targets'],target,e.action_scale,(self.deadline-e.steps)*self.dt)
            self.previous = bounded_policy_action(a,self.previous,e.action_scale,self.dt,self.cfg['deployment_limits'])
            actions.append(self.apply(self.previous.copy(),target))
            contacts.append(e.last_obs['grasp_assist'][::2])
        return np.array(actions), np.array(contacts)

    def local_paper(self):
        return (self.features.sampler.sample(self.env.last_obs['paper_positions'])-self.goal.origin)@self.goal.basis
