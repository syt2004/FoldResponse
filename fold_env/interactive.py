"""Interactive hand actions with optional, explicitly recorded grasp assistance.

The observation is geometric/kinematic, not a full material-history Markov state.
This is an interaction adapter, not yet a batched Gymnasium training backend.
"""

import json
import time

import numpy as np
from scipy.spatial.transform import Rotation
def view(*args, **kwargs):
    """Load the native binding only for operations that access native geometry."""
    from uipc import view as native_view
    return native_view(*args, **kwargs)


class HandPaperEnv:
    action_shape = (56,)  # Per hand: world xyz velocity, world rotation, 22 joints.

    def __init__(self, context, frame_skip=4, horizon=250, workspace_bounds=None, action_scale=None):
        if frame_skip < 1 or horizon < 1:
            raise ValueError("frame_skip and horizon must be positive")
        self.c = context
        self.world = context["world"]
        self.args = context["args"]
        self.hands = context["hands"]
        self.grasp_assist = None
        self.initial_assist_state = None
        self.support_assist = None
        self.initial_support_state = None
        self.constraint_release = None
        self.initial_constraint_release = None
        self.grip_release_strength = None
        self.initial_grip_release_strength_state = None
        self.initial_contact_cache = dict(left=0, right=0)
        self.last_hand_contacts = self.initial_contact_cache.copy()
        self.release_drag_pending=False
        self.initial_release_drag_pending=False
        self.paper_drag_events=[]
        self.last_paper_drag_state=None
        self.capture_drag_transition=None
        self.initial_capture_drag_state=None
        self.hand_floor_vertices=None
        self.configure_proxy_acceptance(getattr(self.args,'hand_proxy_affine_acceptance_limit',None))
        if self.args.grasp_assist:
            from pathlib import Path
            from fold_env.grasp_assist import GraspAssist
            from fold_env.hand_kinematics import HandKinematics
            root = Path(__file__).resolve().parents[1]
            self.grasp_assist = GraspAssist({side: HandKinematics(root/'outputs/validation/sharpa_dynamics'/side)
                                            for side, *_ in self.hands}, frame=self.args.grasp_assist_frame)
            self.grasp_assist.config['contact_mode'] = self.args.grasp_assist_contact_mode
            if getattr(self.args, 'assist_material_selection', False):
                self.grasp_assist.config['material_selection'] = 'goal_moving_material_nearest_v1'
            if getattr(self.args, 'flip_carry_assist', False):
                from fold_env.grasp_assist import FLIP_CARRY_CONFIG
                self.grasp_assist.config['flip_carry'] = dict(FLIP_CARRY_CONFIG)
            if getattr(self.args, 'assist_capture_radius_m', None) is not None:
                self.grasp_assist.config['capture_radius_m'] = self.args.assist_capture_radius_m
            geo = context['paper_slot'].geometry()
            self.base_assist_strength = np.asarray(view(geo.vertices().find('strength_ratio'))).reshape(-1).copy()
            if self.args.paper_drag_rate:
                self.grasp_assist.config['paper_drag_rate_s'] = self.args.paper_drag_rate
                if self.args.paper_drag_mode != 'always':
                    self.grasp_assist.config['paper_drag_mode'] = self.args.paper_drag_mode
            if getattr(self.args, 'paper_held_drag_rate', 0.):
                self.grasp_assist.config['paper_held_drag_rate_s'] = self.args.paper_held_drag_rate
            if self.args.paper_score_pattern:
                from fold_env.scored_paper import score_profile
                self.grasp_assist.config['scored_paper'] = score_profile(root/self.args.paper_score_pattern)
            if self.args.paper_assist_stiffness is not None:
                self.grasp_assist.config.update(strength_ratio=None,
                    stiffness_npm=self.args.paper_assist_stiffness, normalization='native_mass_dt_v1')
        if getattr(self.args,'hand_floor',False):
            from pathlib import Path
            from fold_env.hand_kinematics import HandKinematics
            from fold_env.scene_layout import HAND_FLOOR
            root=Path(__file__).resolve().parents[1]
            self.hand_floor_vertices={}
            for side,*_ in self.hands:
                hand=HandKinematics(root/'outputs/validation/sharpa_dynamics'/side)
                self.hand_floor_vertices[side]=[hand.data[f'body{i}_vertices']
                                               for i in range(len(hand.meta['bodies']))]
            if self.grasp_assist is not None:
                self.grasp_assist.config['hand_floor']=dict(HAND_FLOOR)
        if self.args.support_assist:
            from fold_env.support_assist import SupportAssist
            self.support_assist = SupportAssist(context['paper_rest'], getattr(self.args,'support_max_vertices',12))
            self.grasp_assist.config['support_fixture'] = self.support_assist.config
        if self.args.assist_release_seconds:
            from fold_env.constraint_release import ConstraintRelease
            self.constraint_release = ConstraintRelease(len(context['paper_rest']), self.args.assist_release_seconds, self.args.dt)
            self.grasp_assist.config['constraint_release'] = self.constraint_release.config
        if getattr(self.args,'preserve_grip_release_strength',False):
            if self.grasp_assist is None or self.constraint_release is None:
                raise ValueError('Grip-strength continuity requires an assisted scene with release fading')
            from fold_env.release_continuity import FadingGripStrength,GRIP_STRENGTH_CONTINUITY_V1
            self.grip_release_strength=FadingGripStrength(len(context['paper_rest']))
            self.grasp_assist.config['grip_release_strength']=GRIP_STRENGTH_CONTINUITY_V1
        self.motions = context["grasp_motions"]
        self.frame_skip = frame_skip
        self.horizon = horizon
        from fold_env.imitation import ACTION_SCALE
        self.action_scale = np.array(ACTION_SCALE if action_scale is None else action_scale, dtype=float)
        if self.action_scale.shape != (56,) or not np.isfinite(self.action_scale).all() or np.any(self.action_scale <= 0):
            raise ValueError('Invalid action normalization')
        self.workspace_bounds = None if workspace_bounds is None else np.asarray(workspace_bounds, dtype=float)
        if self.workspace_bounds is not None:
            if (self.workspace_bounds.shape != (2, 3)
                or not np.isfinite(self.workspace_bounds).all()
                or not np.all(self.workspace_bounds[0] < self.workspace_bounds[1])):
                raise ValueError('Invalid wrist workspace bounds')
        self.observers = []
        self.initial_frame = context["start_frame"]
        if not self.args.paper or len(self.motions) != 2:
            raise ValueError(
                "Interactive scene requires two hands, paper and a target motion"
            )
        if context['resume'] is None:
            self.world.retrieve()
            if not self.world.dump():
                raise RuntimeError('Cannot save initial native state')
        self.initial_hand_transforms = {
            side: np.array([view(s.geometry().transforms())[0] for s in slots])
            for side, slots, *_ in self.hands
        }
        self.initial_controls = {
            side: {k: v.copy() for k, v in control.items()}
            for side, _, _, _, _, _, control, *_ in self.hands
        }
        self.original_sample = {
            side: motion.sample for side, motion in self.motions.items()
        }
        self.initial_targets = {
            side: sample(self.initial_frame / self.args.steps)
            for side, sample in self.original_sample.items()
        }
        rest = context["paper_rest"]
        rest_tri=rest[context['paper_faces']]
        self.paper_triangle_areas=np.linalg.norm(np.cross(rest_tri[:,1]-rest_tri[:,0],
                                                          rest_tri[:,2]-rest_tri[:,0]),axis=1)/2
        longest_edge = np.linalg.norm(rest_tri-np.roll(rest_tri, 1, axis=1), axis=2).max(axis=1)
        self.paper_triangle_altitudes = 2*self.paper_triangle_areas/longest_edge
        from fold_env.tasks import MaterialSampler
        self.right = np.flatnonzero(rest[:, 0] > 0.01)
        # This legacy diagnostic is geometric, not a task success criterion.
        # Material interpolation also works when left/right vertices differ.
        self.left_sampler = MaterialSampler(rest, context['paper_faces'],
                                             rest[self.right][:, [0, 2]] * [-1, 1])
        self.history = {}
        for side, motion in self.motions.items():
            motion.sample = lambda fraction, side=side: self.target_at(side, fraction)
        self.done = True

    def configure_capture_drag(self,config,state=None):
        from fold_env.paper_drag import CaptureDragTransition,RELEASE_STEP_DRAG_MODE
        if self.grasp_assist is None or self.args.paper_drag_mode!=RELEASE_STEP_DRAG_MODE:
            raise ValueError('Capture drag transition requires the existing assisted release-step schedule')
        self.capture_drag_transition=CaptureDragTransition(config,self.args.dt,self.args.paper_drag_rate)
        self.capture_drag_transition.restore(state)
        self.initial_capture_drag_state=self.capture_drag_transition.snapshot()

    def configure_proxy_acceptance(self, limit):
        self.hand_affine_proxy_mask=None
        if limit is not None:
            from pathlib import Path
            from fold_env.hand_health import meshless_proxy_mask
            surface_limit=getattr(self.args,'hand_affine_acceptance_limit',.01)
            if not np.isfinite(limit) or not surface_limit<=limit<=.05:
                raise ValueError('Meshless proxy acceptance must preserve surface threshold and stay<=.05')
            root=Path(__file__).resolve().parents[1]/'outputs/validation/sharpa_dynamics'
            metadata=[json.loads((root/(side+'.json')).read_text()) for side,*_ in self.hands]
            self.hand_affine_proxy_mask=meshless_proxy_mask(metadata)
        self.args.hand_proxy_affine_acceptance_limit=limit

    def target_at(self, side, fraction):
        frame = round(fraction * self.args.steps)
        if frame in self.history:
            wrist, joints = self.history[frame][side]
            return wrist.copy(), joints.copy()
        return self.original_sample[side](fraction)

    def check_hand_floor(self, obs):
        if self.hand_floor_vertices is not None:
            from fold_env.scene_layout import HAND_FLOOR_HEIGHT_M,minimum_hand_heights
            heights=minimum_hand_heights(obs['hand_transforms'],self.hand_floor_vertices)
            if min(heights.values()) < HAND_FLOOR_HEIGHT_M-1e-6:
                raise RuntimeError(f'hand_floor_penetration: height_m={heights}, floor_m={HAND_FLOOR_HEIGHT_M}')

    def hand_paper_contacts(self):
        """Native active hand/paper contacts, used for final withdrawal checks."""
        per_hand = dict(left=0, right=0)
        for primitive, geometry in self.c['contact_geometries'].items():
            self.c['contact_feature'].contact_energy(primitive, geometry)
            if not geometry.instances().size():
                continue
            topo = np.asarray(view(geometry.instances().find('topo'))).reshape(geometry.instances().size(), -1)
            energy = np.asarray(view(geometry.instances().find('energy'))).reshape(-1)
            paper = (topo >= self.c['paper_offset']) & (topo < self.c['paper_offset']+len(self.c['paper_rest']))
            for side, ranges in self.c['hand_vertex_ranges'].items():
                hand = np.zeros(topo.shape, bool)
                for low, high in ranges:
                    hand |= (topo >= low) & (topo < high)
                per_hand[side] += int((paper.any(axis=1) & hand.any(axis=1) & (energy > 0)).sum())
        return per_hand

    def failure_contact_detail(self):
        """Read native contact stencils only for a rejected-frame diagnostic."""
        from fold_env.hand_health import contact_pair_summary
        result = {}
        for primitive, geometry in self.c['contact_geometries'].items():
            self.c['contact_feature'].contact_energy(primitive, geometry)
            size = geometry.instances().size()
            if not size:
                result[primitive] = []
                continue
            topology = np.asarray(view(geometry.instances().find('topo'))).reshape(size, -1)
            energy = np.asarray(view(geometry.instances().find('energy'))).reshape(-1)
            result[primitive] = contact_pair_summary(
                topology, energy, self.c['hand_vertex_ranges'],
                (self.c['paper_offset'], self.c['paper_offset'] + len(self.c['paper_rest'])))
        return result

    def observe(self):
        paper = (
            np.asarray(view(self.c["paper_slot"].geometry().positions()))
            .reshape(-1, 3)
            .copy()
        )
        transforms, joints, velocities, targets = [], [], [], []
        for side, slots, joint, _, _, _, control, *_ in self.hands:
            transforms.append(
                np.array([view(s.geometry().transforms())[0] for s in slots])
            )
            joints.append(
                np.asarray(view(joint.geometry().edges().find("angle")))
                .reshape(-1)
                .copy()
            )
            velocities.append(control["velocity"].copy())
            wrist, q = self.history[self.world.frame()][side]
            targets.extend([wrist.ravel(), q])
        previous = getattr(self, "previous_paper", paper)
        result = {
            "paper_positions": paper,
            "paper_velocity": (paper - previous) / self.args.dt,
            "hand_transforms": np.asarray(transforms),
            "joint_positions": np.asarray(joints),
            "joint_velocity": np.asarray(velocities),
            "targets": np.concatenate(targets),
        }
        if self.grasp_assist is not None:
            result['grasp_assist'] = self.grasp_assist.features()
        if self.support_assist is not None:
            result['support_assist'] = self.support_assist.features()
        if self.constraint_release is not None:
            result['constraint_release_weights'] = self.constraint_release.weights.copy()
            result['constraint_release_targets'] = self.constraint_release.targets.copy()
        return result

    def set_assist_goal(self, goal, sample_uv):
        if self.grasp_assist is not None:
            self.grasp_assist.operation = goal.operation
        if self.grasp_assist is not None and getattr(self.args, 'assist_material_selection', False):
            self.grasp_assist.configure_material_selection(self.c['paper_rest'], goal, sample_uv)
        if self.support_assist is not None:
            self.support_assist.configure(goal, sample_uv)
            if hasattr(self, 'last_obs'):
                self.last_obs['support_assist'] = self.support_assist.features()

    def grasp_holds(self):
        """Effective hold availability; native contact counts stay separate."""
        # recover() restores geometry, but does not rebuild contact-energy
        # exporter buffers. Use the cache from the last accepted physical step.
        contacts = self.last_hand_contacts.copy()
        if self.grasp_assist is not None:
            for side, count in self.grasp_assist.counts().items():
                contacts[side] += count
        if self.support_assist is not None:
            contacts['support_fixture'] = len(self.support_assist.state['ids'])
        if self.constraint_release is not None:
            contacts['pending_release'] = self.constraint_release.pending()
        return contacts

    def reset(self, *, seed=None, options=None):
        del seed, options  # Fixed native checkpoint, no random initial-state claim.
        self.release_drag_pending=self.initial_release_drag_pending
        self.paper_drag_events=[]
        self.last_paper_drag_state=None
        if self.capture_drag_transition is not None:
            self.capture_drag_transition.restore(self.initial_capture_drag_state)
        if not self.world.recover(self.initial_frame):
            raise RuntimeError("Native reset failed")
        self.world.retrieve()
        if self.grasp_assist is not None:
            self.grasp_assist.restore(self.initial_assist_state)
        if self.support_assist is not None:
            self.support_assist.restore(self.initial_support_state)
        if self.constraint_release is not None:
            self.constraint_release.restore(self.initial_constraint_release)
        if self.grip_release_strength is not None:
            self.grip_release_strength.restore(self.initial_grip_release_strength_state,self.grasp_assist.state)
        self.last_hand_contacts = self.initial_contact_cache.copy()
        if self.world.frame() != self.initial_frame:
            raise RuntimeError("Native reset frame mismatch")
        for side, _, _, _, _, _, control, *_ in self.hands:
            control.update(
                {k: v.copy() for k, v in self.initial_controls[side].items()}
            )
        self.history = {
            frame: {
                side: sample(frame / self.args.steps)
                for side, sample in self.original_sample.items()
            }
            for frame in range(self.initial_frame - 2, self.initial_frame + 1)
        }
        if hasattr(self,'initial_target_history'):
            self.history={frame:{side:(w.copy(),q.copy()) for side,(w,q) in targets.items()}
                          for frame,targets in self.initial_target_history.items()}
        resume = self.c["resume"]
        self.previous_paper = (resume["paper_states"][-2].copy() if resume is not None
                               else self.c['paper_rest'].copy())
        obs = self.observe()
        self.check_hand_floor(obs)
        if hasattr(self,'initial_joint_velocity'):
            obs['joint_velocity']=self.initial_joint_velocity.copy()
        expected = resume["paper_states"][-1] if resume is not None else self.c['paper_rest']
        if not np.allclose(obs["paper_positions"], expected, rtol=0, atol=1e-10):
            raise RuntimeError("Reset paper mismatch")
        for i, (side, *_rest) in enumerate(self.hands):
            if not np.allclose(
                obs["hand_transforms"][i],
                self.initial_hand_transforms[side],
                rtol=0,
                atol=1e-10,
            ):
                raise RuntimeError("Reset hand mismatch")
        self.steps = 0
        self.done = False
        self.last_obs = obs
        self.last_gap = self.gap(obs)
        return obs, {"reset_frame": self.initial_frame, "fixed_checkpoint": True}

    def gap(self, obs):
        q = obs["paper_positions"]
        return float(np.linalg.norm(q[self.right] - self.left_sampler.sample(q), axis=1).mean())

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset before step")
        action = np.asarray(action, dtype=float)
        if (
            action.shape != self.action_shape
            or not np.isfinite(action).all()
            or np.max(abs(action)) > 1
        ):
            raise ValueError("Action must be 56 finite values in [-1, 1]")
        start = time.monotonic()
        stats = {}
        paper_failure_detail = None
        hand_failure_detail = None
        solver_failure_detail = None
        local_mesh_detail = dict(applied=False)
        try:
            for _ in range(self.frame_skip):
                frame = self.world.frame()
                targets = {}
                for i, (side, _, _, _, lower, upper, *_rest) in enumerate(self.hands):
                    a = (action*self.action_scale)[i * 28 : (i + 1) * 28]
                    wrist, q = self.history[frame][side]
                    wrist = wrist.copy()
                    wrist[:3, 3] += a[:3] * self.args.dt
                    origin = self.initial_targets[side][0][:3, 3]
                    low, high = ((origin - .4, origin + .4) if self.workspace_bounds is None
                                 else self.workspace_bounds)
                    wrist[:3, 3] = np.clip(wrist[:3, 3], low, high)
                    wrist[:3, :3] = (
                        Rotation.from_rotvec(a[3:6] * self.args.dt).as_matrix()
                        @ wrist[:3, :3]
                    )
                    targets[side] = (
                        wrist,
                        np.clip(q + a[6:] * self.args.dt, lower, upper),
                    )
                self.history[frame + 1] = targets
                self.previous_paper = self.last_obs["paper_positions"].copy()
                if self.grasp_assist is not None:
                    captured_before=any(self.grasp_assist.counts().values())
                    self.grasp_assist.current_frame=frame+1
                    mask, aim = self.grasp_assist.update(self.previous_paper,
                                                       self.last_obs['hand_transforms'], targets)
                    if self.support_assist is not None:
                        # Contact feature buffers are populated by advance(),
                        # not by checkpoint recovery. Use the previous valid
                        # step's cache rather than querying stale native arrays.
                        touching = bool(mask.any() or sum(self.last_hand_contacts.values()))
                        fixed_mask, fixed_aim = self.support_assist.update(self.previous_paper, touching, mask)
                        aim[fixed_mask.astype(bool)] = fixed_aim[fixed_mask.astype(bool)]
                        mask |= fixed_mask
                    geo = self.c['paper_slot'].geometry()
                    weight = mask.astype(float)
                    if self.constraint_release is not None:
                        mask, aim, weight = self.constraint_release.update(mask, aim)
                    from fold_env.paper_drag import paper_drag_step,RELEASE_DRAG_MODES
                    captured_after=any(self.grasp_assist.counts().values())
                    drag_rate,self.release_drag_pending=paper_drag_step(self.args.paper_drag_mode,
                        self.args.paper_drag_rate,getattr(self.args,'paper_held_drag_rate',0.),
                        captured_before,captured_after,sum(self.last_hand_contacts.values()),
                        self.release_drag_pending)
                    if self.capture_drag_transition is not None:
                        drag_rate=self.capture_drag_transition.apply(drag_rate,captured_before,captured_after)
                    drag_state=(drag_rate,self.release_drag_pending)
                    if (self.args.paper_drag_mode in RELEASE_DRAG_MODES and
                            drag_state!=self.last_paper_drag_state):
                        self.paper_drag_events.append(dict(native_frame=frame+1,rate_s=drag_rate,
                            pending_contact_clearance=self.release_drag_pending,
                            captured_before=captured_before,captured_after=captured_after,
                            previous_valid_hand_contacts=dict(self.last_hand_contacts)))
                    self.last_paper_drag_state=drag_state
                    if self.constraint_release is not None or self.args.paper_drag_rate or drag_rate:
                        strength = self.base_assist_strength*weight
                        if self.grip_release_strength is not None or self.grasp_assist.config.get('fold_panel_carry',{}).get('strength_scale',1.)!=1.:
                            from fold_env.grasp_assist import panel_strength_weights
                            factors=panel_strength_weights(len(weight),self.grasp_assist.config,
                                self.grasp_assist.panel_carry_allowed,self.grasp_assist.state,
                                fixed_mask if self.support_assist is not None else None)
                            if self.grip_release_strength is not None:
                                factors=self.grip_release_strength.apply(factors,self.grasp_assist.state,weight,frame+1)
                            strength*=factors
                        if drag_rate:
                            # m*gamma*v drag contributes .5*m*gamma*dt*|x-x_prev|²
                            # to the implicit step objective. Combine quadratics;
                            # the drag target is always the previous actual state.
                            drag = drag_rate*self.args.dt
                            aim = (strength[:, None]*aim+drag*self.previous_paper)/(strength[:, None]+drag)
                            strength += drag
                            mask[:] = 1
                        view(geo.vertices().find('strength_ratio')).reshape(-1)[:] = strength
                    view(geo.vertices().find('is_constrained')).reshape(-1)[:] = mask
                    view(geo.vertices().find('aim_position')).reshape(-1, 3)[:] = aim
                self.world.advance()
                self.world.retrieve()
                stats = self.c["engine"].frame_stats()
                if (
                    not stats.get("completed")
                    or not stats.get("converged")
                    or stats.get("hit_newton_limit")
                ):
                    # Preserve the rejected contact state for diagnosis only.
                    # The returned policy observation is still last_obs.
                    solver_failure_detail = dict(frame=int(self.world.frame()))
                    try:
                        # A rejected solve can leave topology and energy buffers
                        # with different sizes. Exporting them aborts in C++;
                        # Python exception handling cannot recover from that.
                        solver_failure_detail['contact_export_skipped'] = 'unconverged_native_buffers'
                        from fold_env.hand_health import affine_failure_detail
                        solver_failure_detail['state_detail'] = affine_failure_detail(
                            self.observe(), [hand[0] for hand in self.hands], self.world.frame())
                    except Exception as diagnostic_error:
                        solver_failure_detail['diagnostic_error'] = repr(diagnostic_error)
                    raise RuntimeError("solver_nonconvergence")
                obs = self.observe()
                if not all(np.isfinite(x).all() for x in obs.values()):
                    raise RuntimeError("nonfinite_state")
                self.check_hand_floor(obs)
                from fold_env.hand_health import affine_acceptance
                affine_limit = getattr(self.args, 'hand_affine_acceptance_limit', 0.01)
                affine_ok,affine_metrics=affine_acceptance(obs['hand_transforms'],affine_limit,
                    self.hand_affine_proxy_mask,getattr(self.args,'hand_proxy_affine_acceptance_limit',None))
                affine_strain=affine_metrics['hand_affine_strain']
                if not affine_ok:
                    from fold_env.hand_health import affine_failure_detail
                    hand_failure_detail=affine_failure_detail(
                        obs,[hand[0] for hand in self.hands],self.world.frame(),limit=affine_limit)
                    hand_failure_detail['contact_export_skipped'] = 'rejected_frame_diagnostics'
                    hand_failure_detail['meshless_proxy_acceptance_limit']=getattr(self.args,'hand_proxy_affine_acceptance_limit',None)
                    hand_failure_detail.update(affine_metrics)
                    raise RuntimeError("hand_affine_strain")
                for i, (
                    _,
                    _,
                    _,
                    _,
                    lower,
                    upper,
                    control,
                    effort,
                    velocity_limit,
                    _,
                ) in enumerate(self.hands):
                    q = obs["joint_positions"][i]
                    if getattr(self.args, 'native_servo', False):
                        from fold_env.hand_control import update_native_servo_torque
                        update_native_servo_torque(control, q)
                    speed = (q - self.last_obs["joint_positions"][i]) / self.args.dt
                    obs["joint_velocity"][i] = speed
                    if np.maximum(lower - q, q - upper).max() > 0.01:
                        j=int(np.argmax(np.maximum(lower-q,q-upper)))
                        raise RuntimeError(f"joint_limit_violation: hand={self.hands[i][0]}, joint={j}, "
                                           f"angle={q[j]:.6f}, bounds=[{lower[j]:.6f},{upper[j]:.6f}] rad")
                    if (abs(control["torque"]) > effort * 1.000001).any():
                        j=int(np.argmax(abs(control['torque'])/np.maximum(effort,1e-12)))
                        raise RuntimeError(f"effort_limit_violation: hand={self.hands[i][0]}, joint={j}, "
                                           f"torque={control['torque'][j]:.6f}, limit={effort[j]:.6f}, "
                                           f"speed={speed[j]:.6f}, speed_limit={velocity_limit[j]:.6f}")
                    if (abs(speed) > velocity_limit * 1.05).any():
                        j=int(np.argmax(abs(speed)/velocity_limit))
                        raise RuntimeError(f"joint_velocity_violation: hand={self.hands[i][0]}, joint={j}, "
                                           f"speed={speed[j]:.6f}, limit={velocity_limit[j]:.6f} rad/s")
                tri = obs["paper_positions"][self.c["paper_faces"]]
                ds = np.stack((tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=2)
                per_triangle_strain=abs(np.linalg.svd(ds @ self.c['inv_dm'],compute_uv=False)-1).max(axis=1)
                strain=float(per_triangle_strain.max())
                order=np.argsort(per_triangle_strain)
                accumulated=np.cumsum(self.paper_triangle_areas[order])/self.paper_triangle_areas.sum()
                bulk_strain=float(per_triangle_strain[order[np.searchsorted(accumulated,.99)]])
                strained_area=float(self.paper_triangle_areas[per_triangle_strain>.02].sum()/self.paper_triangle_areas.sum())
                clearance = float(
                    obs["paper_positions"][:, 1].min() - self.c["support_height"] - 5e-5
                )
                # Tiny crease-intersection triangles can have micrometer-scale
                # residuals above 2% while the rest of the sheet is inextensible.
                # Separate local and area-weighted bulk guards; these do not
                # change the constitutive model, collision solve or state.
                local_ok=strain<=.05
                local_mesh_detail=dict(applied=False)
                if not local_ok:
                    from fold_env.paper_health import localized_strain_exception
                    local_ok,local_mesh_detail=localized_strain_exception(
                        self.c['paper_rest'][self.c['paper_faces']],tri,
                        per_triangle_strain,self.paper_triangle_areas)
                paper_ok = local_ok and bulk_strain <= .02 and clearance >= -1e-6
                if self.grasp_assist is not None:
                    from fold_env.grasp_assist import assisted_paper_limits, assisted_local_strain_check
                    limits = assisted_paper_limits(self.grasp_assist.config.get('scored_paper'))
                    assisted_local_ok, assisted_detail = assisted_local_strain_check(
                        per_triangle_strain, self.paper_triangle_areas, self.paper_triangle_altitudes,
                        self.c['paper_rest'][self.c['paper_faces']],tri,
                        profile=self.grasp_assist.config.get('scored_paper'))
                    local_mesh_detail['assisted_fine_mesh'] = assisted_detail
                    paper_ok = (assisted_local_ok
                                and bulk_strain <= limits['area_weighted_p99']
                                and strained_area <= limits['area_fraction_over_2pct']
                                and clearance >= limits['support_clearance_m'])
                if not paper_ok:
                    worst = np.argsort(per_triangle_strain)[-5:][::-1]
                    paper_failure_detail = dict(
                        frame=int(self.world.frame()),
                        worst_triangles=[dict(
                            triangle=int(i),
                            strain=float(per_triangle_strain[i]),
                            area_m2=float(self.paper_triangle_areas[i]),
                            rest_vertices=self.c['paper_rest'][self.c['paper_faces'][i]].tolist(),
                            vertices=tri[i].tolist()) for i in worst])
                    raise RuntimeError(f"paper_state_out_of_bounds: max_principal_strain={strain:.8f}, "
                                       f"area_weighted_p99_strain={bulk_strain:.8f}, area_fraction_over_2pct={strained_area:.9g}, "
                                       f"support_clearance_m={clearance:.9g}")
                self.last_obs = obs
                if self.capture_drag_transition is not None:
                    self.capture_drag_transition.observe_valid_solve(stats['newton_iterations'])
                if self.support_assist is not None:
                    self.last_hand_contacts = self.hand_paper_contacts()
                for observer in self.observers:
                    observer(obs)
                # Only three target frames are needed for inertial feedforward.
                self.history = {k: v for k, v in self.history.items() if k >= frame - 1}
        except RuntimeError as error:
            self.done = True
            return (
                self.last_obs,
                -1.0,
                True,
                False,
                {
                    "physics_failure": str(error),
                    "solver": stats,
                    "returned_last_valid_observation": True,
                    "paper_failure_detail": paper_failure_detail,
                    "hand_failure_detail": hand_failure_detail,
                    "solver_failure_detail": solver_failure_detail,
                    "local_mesh_tolerance": local_mesh_detail,
                    "wall_seconds": time.monotonic() - start,
                },
            )
        self.steps += 1
        gap = self.gap(obs)
        reward = (self.last_gap - gap) / 0.4 - 0.0001 * float(np.mean(action**2))
        self.last_gap = gap
        self.done = self.steps >= self.horizon
        return (
            obs,
            reward,
            False,
            self.done,
            {
                "pair_gap_m": gap,
                "hand_affine_strain": affine_strain,
                "hand_surface_affine_strain": affine_metrics['hand_surface_affine_strain'],
                "hand_proxy_affine_strain": affine_metrics['hand_proxy_affine_strain'],
                "hand_affine_review_required": affine_strain > 0.01,
                "max_principal_strain": strain,
                "area_weighted_p99_strain": bulk_strain,
                "area_fraction_over_2pct": strained_area,
                "local_mesh_tolerance": local_mesh_detail,
                "solver": stats,
                "wall_seconds": time.monotonic() - start,
                "success_evaluated": False,
                "grasp_assist": None if self.grasp_assist is None else self.grasp_assist.snapshot(),
            },
        )


def smoke(context):
    env = HandPaperEnv(context)
    records = []
    count = context["args"].interaction_smoke_steps
    for name, sign in [("hold", 0), ("lift", 1), ("lower", -1)]:
        obs, info = env.reset()
        initial = obs["paper_positions"].copy()
        rows = []
        action = np.zeros(56)
        action[[1, 29]] = 0.2 * sign
        for _ in range(count):
            obs, reward, terminated, truncated, info = env.step(action)
            rows.append(
                {
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                    **info,
                }
            )
            if terminated or truncated:
                break
        records.append(
            {
                "name": name,
                "steps": rows,
                "paper_displacement_max_m": float(
                    np.linalg.norm(obs["paper_positions"] - initial, axis=1).max()
                ),
            }
        )
        print(
            json.dumps(
                {"interaction_episode": name, "steps": len(rows), "last_info": info}
            ),
            flush=True,
        )
    # Recovery is exercised after each trajectory; compare the exact native state again.
    env.reset()
    report = {
        "episodes": records,
        "reset_verified": True,
        "passed": all(
            len(r["steps"]) == count and not any(s["terminated"] for s in r["steps"])
            for r in records
        ),
        "scope": "Fixed grasp checkpoint, 3 short episodes; no PPO or broad exploration claim",
    }
    (context["out"] / "interaction_smoke.json").write_text(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("Interaction smoke failed; see report")


def recovery_smoke(context):
    """Induce a real solver-budget failure, then restore and recover native state."""
    env = HandPaperEnv(context, frame_skip=1)
    initial, _ = env.reset()
    limit = view(context["scene"].config().find("newton/max_iter"))
    original = int(limit[0])
    try:
        limit[0] = 1
        action = np.zeros(56)
        action[[1, 29]] = 0.2
        observation, reward, terminated, truncated, failure = env.step(action)
    finally:
        limit[0] = original
    if (
        not terminated
        or truncated
        or failure.get("physics_failure") != "solver_nonconvergence"
    ):
        raise RuntimeError(
            "Fault injection did not produce the expected solver failure"
        )
    if not all(np.array_equal(observation[k], initial[k]) for k in initial):
        raise RuntimeError("Failed state leaked into returned observation")
    blocked = False
    try:
        env.step(np.zeros(56))
    except RuntimeError:
        blocked = True
    reset_obs, _ = env.reset()
    _, _, terminated, truncated, recovered = env.step(np.zeros(56))
    report = {
        "passed": blocked and not terminated and not truncated,
        "failure": failure,
        "failure_reward": reward,
        "step_before_reset_rejected": blocked,
        "reset_paper_error_m": float(
            abs(reset_obs["paper_positions"] - initial["paper_positions"]).max()
        ),
        "post_reset_step": recovered,
        "restored_newton_budget": original,
        "scope": "Real max_iter=1 fault injection; normal solver budget restored before reset",
    }
    (context["out"] / "interaction_recovery.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report), flush=True)
    if not report["passed"]:
        raise RuntimeError("Native failure/recovery smoke failed")
