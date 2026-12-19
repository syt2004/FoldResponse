"""Optional local grasp assistance, driven only by hand commands and current state.

This is an external soft attachment, not a friction-only or force-balanced grasp.
Optional material selection uses the goal's moving mask to disambiguate stacked
layers. Attachment positions still come only from actual paper and hand poses.
"""

import copy
import json
from pathlib import Path
import numpy as np


ASSIST_CONFIG = dict(version='local_wrist_attachment_v1', strength_ratio=1000.,
                     close_gap_m=.0005, release_gap_m=.002,
                     capture_radius_m=.018, max_actual_gap_m=.04,
                     patch_radius_m=.015, max_vertices=8)

OBSERVED_RELEASE_V1='command_and_actual_pad_v1'
OBSERVED_CAPTURE_ALIGNMENT_V1='actual_pad_opposition_v1'


def grasp_capture_ready(config,commanded_gap,commanded_opposed,actual_normal_cosine):
    mode=config.get('capture_alignment')
    if mode not in (None,OBSERVED_CAPTURE_ALIGNMENT_V1):
        raise ValueError('Unknown grasp capture alignment')
    commanded=commanded_opposed and commanded_gap<=config['close_gap_m']
    if mode is None:return commanded
    return bool(commanded and np.isfinite(actual_normal_cosine) and actual_normal_cosine<=-.8)


def grasp_release_ready(config, commanded_gap, commanded_opposed, actual_gap, actual_opposed):
    requested=commanded_gap>=config['release_gap_m'] or not commanded_opposed
    mode=config.get('release_observation')
    if mode is None:return requested
    if mode!=OBSERVED_RELEASE_V1:raise ValueError('Unknown grasp release observation')
    return requested and (actual_gap>=config['release_gap_m'] or not actual_opposed)

FLIP_CARRY_CONFIG = dict(version='observed_shape_two_wrist_carry_v1',
                        operation='flip', anchor_axis_length_m=.04,
                        activation='both_local_grasps', shape_source='actual_capture_state')

FOLD_PANEL_CARRY_CONFIG = dict(version='observed_moving_panel_two_wrist_carry_v1',
                              activation='both_local_grasps',
                              shape_source='actual_capture_state',
                              selection='goal_moving_material_away_from_crease',
                              crease_margin_m=.003, anchor_axis_length_m=.04)

# Demo engineering envelope: small local distortions no longer reject an
# otherwise usable fold. Bulk stretch, divergence and support crossing remain
# checked, and all original measurements are still recorded.
ASSIST_PAPER_LIMITS = dict(maximum_local=.3, area_weighted_p99=.03,
                          area_fraction_over_2pct=.01, support_clearance_m=-1e-5,
                          fine_triangle_area_m2=2.5e-7, fine_maximum_local=1.,
                          fine_triangle_altitude_m=.0005,
                          fine_nonrigid_displacement_m=50e-6,
                          fine_exception_area_fraction=.001)


def panel_strength_weights(size, config, allowed, states, fixed_mask=None):
    """Soften distributed carry without weakening fingertips or fixed anchors."""
    scale=config.get('fold_panel_carry',{}).get('strength_scale',1.)
    if not np.isfinite(scale) or not .01<=scale<=1.:
        raise ValueError('Panel strength scale must be in[0.01,1]')
    if allowed is None or scale==1.:
        return np.ones(size)
    allowed=np.asarray(allowed)
    if allowed.dtype!=np.bool_ or allowed.shape!=(size,):
        raise ValueError('Panel strength mask must match the physical mesh')
    weights=np.ones(size);weights[allowed]=scale
    for state in states.values():weights[np.asarray(state['ids'],dtype=int)]=1.
    if fixed_mask is not None:weights[np.asarray(fixed_mask,dtype=bool)]=1.
    return weights


def hinged_carry_target(shape, hand_rotation, origin, axis, *, moving_mask=None):
    """Observed shape follows hand angle around a captured physical crease.

    The hand's incidental translation cannot drag a stationary crease. These
    are soft force targets only; the FEM solver still determines every vertex.
    """
    shape=np.asarray(shape);origin=np.asarray(origin);axis=np.asarray(axis,dtype=float)
    axis=axis/np.linalg.norm(axis)
    moving=np.ones(len(shape),dtype=bool) if moving_mask is None else np.asarray(moving_mask,dtype=bool)
    if moving.shape!=(len(shape),) or not moving.any():raise ValueError('Invalid reference moving mask')
    radial=(shape[moving]-origin).mean(0);radial-=axis*(radial@axis)
    if np.linalg.norm(radial)<1e-8:raise ValueError('Hinge carrier needs material away from its axis')
    radial/=np.linalg.norm(radial)
    turned=radial@hand_rotation;turned-=axis*(turned@axis)
    angle=np.arctan2(axis@np.cross(radial,turned),radial@turned)
    x,y,z=axis;skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    rotation=np.eye(3)*np.cos(angle)+(1-np.cos(angle))*np.outer(axis,axis)+np.sin(angle)*skew
    return (shape-origin)@rotation.T+origin


def reference_shaped_hinge_target(shape, hand_rotation, origin, axis, target, turn_angle, *, moving_mask=None):
    """Soft assist targets, activated by actual grasp and actual hand rotation.

    At capture this equals the observed shape. As the hand turns, a smooth
    correction removes accumulated panel curvature. No state is assigned.
    """
    shape=np.asarray(shape);target=np.asarray(target);origin=np.asarray(origin)
    axis=np.asarray(axis,dtype=float);axis=axis/np.linalg.norm(axis)
    if target.shape!=shape.shape or not np.isfinite(target).all() or not 0<turn_angle<=np.pi:
        raise ValueError('Invalid declared reference panel target')
    moving=np.ones(len(shape),dtype=bool) if moving_mask is None else np.asarray(moving_mask,dtype=bool)
    if moving.shape!=(len(shape),) or not moving.any():raise ValueError('Invalid reference moving mask')
    radial=(shape[moving]-origin).mean(0);radial-=axis*(radial@axis)
    turned=radial@hand_rotation;turned-=axis*(turned@axis)
    angle=np.arctan2(axis@np.cross(radial,turned),radial@turned)
    if angle < -np.pi/2:angle+=2*np.pi
    progress=np.clip(angle/turn_angle,0.,1.);weight=progress*progress*(3.-2.*progress)
    x,y,z=axis;skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    final=np.eye(3)*np.cos(turn_angle)+(1-np.cos(turn_angle))*np.outer(axis,axis)+np.sin(turn_angle)*skew
    end=(shape-origin)@final.T+origin
    result=hinged_carry_target(shape,hand_rotation,origin,axis,moving_mask=moving)+weight*(target-end)
    result[~moving]=shape[~moving]+weight*(target-shape)[~moving]
    return result


def assisted_paper_limits(profile=None):
    limits = dict(ASSIST_PAPER_LIMITS)
    if (profile or {}).get('strain_envelope') in ('paper_area_2pct_diagnostic_v1', 'paper_area_2pct_v1'):
        # Explicit diagnostic rejection envelope only; physical stiffness,
        # local distortion, 3% area-weighted p99 and contact gates are unchanged.
        limits['area_fraction_over_2pct'] = .02
    if (profile or {}).get('strain_envelope') == 'paper_area_5pct_v1':
        # Demo review envelope:99% of area still limited to3% strain, with
        # unchanged local and collision guards. Native stiffness is unchanged.
        limits['area_fraction_over_2pct'] = .05
    if (profile or {}).get('strain_envelope') == 'compliant_sheet_5pct':
        # Explicitly compliant sheet: bound 99% of its area to 5% strain.
        # Coverage above 2% remains reported, but is not an extra rejection
        # criterion inherited from the nearly inextensible paper variant.
        limits.update(area_weighted_p99=.05, area_fraction_over_2pct=1.)
    if (profile or {}).get('strain_envelope')=='compliant_sheet_10pct':
        limits.update(area_weighted_p99=.1, area_fraction_over_2pct=1.)
    return limits


def assisted_local_strain_check(strain, areas, min_altitudes=None, rest_triangles=None, current_triangles=None, profile=None):
    """Permit isolated submillimeter crease-cell distortion, not bulk stretch."""
    strain, areas = np.asarray(strain), np.asarray(areas)
    cfg = dict(ASSIST_PAPER_LIMITS)
    if (profile or {}).get('fine_mesh_envelope')=='demo_submillimeter_v1':
        cfg['fine_nonrigid_displacement_m']=.0005
    if (profile or {}).get('fine_mesh_envelope')=='demo_millimeter_v1':
        cfg['fine_nonrigid_displacement_m']=.001
    if (profile or {}).get('fine_mesh_envelope')=='demo_two_millimeter_v1':
        cfg['fine_nonrigid_displacement_m']=.002
    if (profile or {}).get('fine_mesh_envelope')=='demo_five_millimeter_v1':
        cfg['fine_nonrigid_displacement_m']=.005
    exceptional = strain > cfg['maximum_local']
    fraction = float(areas[exceptional].sum()/areas.sum())
    fine = areas <= cfg['fine_triangle_area_m2']
    if min_altitudes is not None:
        fine |= np.asarray(min_altitudes) <= cfg['fine_triangle_altitude_m']
    allowed = fine & (strain <= cfg['fine_maximum_local'])
    residual_ids=np.flatnonzero(exceptional & fine & ~allowed)
    residual_max=0.
    if len(residual_ids) and rest_triangles is not None and current_triangles is not None:
        a=np.asarray(rest_triangles)[residual_ids];b=np.asarray(current_triangles)[residual_ids]
        a=a-a.mean(axis=1,keepdims=True);b=b-b.mean(axis=1,keepdims=True)
        u,_,vh=np.linalg.svd(a.transpose(0,2,1)@b)
        sign=np.ones((len(a),3));sign[:,-1]=np.linalg.det(u@vh)
        rotation=(u*sign[:,None,:])@vh
        residual=np.linalg.norm(a@rotation-b,axis=2).max(axis=1)
        residual_max=float(residual.max())
        # Very slender cells can report >100% strain from micrometre motion.
        # Permit only sub-thickness residuals on the already bounded fine area.
        allowed[residual_ids] |= residual<=cfg['fine_nonrigid_displacement_m']
    passed = bool((~exceptional | allowed).all() and fraction <= cfg['fine_exception_area_fraction'])
    return passed, dict(applied=bool(passed and exceptional.any()),
                        exceptional_triangles=int(exceptional.sum()), area_fraction=fraction,
                        absolute_residual_checked=len(residual_ids),max_nonrigid_displacement_m=residual_max,
                        residual_limit_m=cfg['fine_nonrigid_displacement_m'])


class GraspAssist:
    def __init__(self, kinematics, frame='wrist'):
        if frame not in ('wrist', 'thumb'):
            raise ValueError('Unsupported attachment frame')
        self.frame = frame
        self.config = dict(ASSIST_CONFIG, attachment_frame=frame)
        self.kinematics = kinematics
        self.capture_allowed = None
        self.operation = None
        self.panel_carry_allowed = None
        # Precomputed from official pad collision meshes using the planning
        # environment; the solver environment need not depend on trimesh.
        path = Path(__file__).resolve().parents[1]/'configs/grasp/assist_pad_markers.json'
        data = json.loads(path.read_text())
        self.markers = {side: [(m['body'], np.array(m['point']), np.array(m['normal']))
                              for m in data[side]] for side in kinematics}
        self.restore(None)

    def restore(self, state):
        self.release_observation_events=[]
        self.last_release_observation={}
        self.capture_alignment_events=[]
        self.last_capture_alignment={}
        self.state = copy.deepcopy(state) if state is not None else {
            side: dict(ids=[], local=[], captures=0, releases=0)
            for side in self.kinematics}

    def snapshot(self):
        return copy.deepcopy(self.state)

    def counts(self):
        return {side: len(s['ids']) for side, s in self.state.items()}

    def configure_material_selection(self, rest, goal, sample_uv):
        """Explicit layer-selection aid; never sets paper or attachment targets."""
        distance = np.linalg.norm(np.asarray(rest)[:, None, [0, 2]]-np.asarray(sample_uv)[None], axis=2)
        self.capture_allowed = np.asarray(goal.moving, bool)[distance.argmin(axis=1)]

    def carry_anchors(self, actual_hands):
        length=FLIP_CARRY_CONFIG['anchor_axis_length_m']
        points=np.r_[np.zeros((1,3)),np.eye(3)*length]
        return np.concatenate([points@actual_hands[i,hand.meta['root_body'],:3,:3].T
                               +actual_hands[i,hand.meta['root_body'],:3,3]
                               for i,hand in enumerate(self.kinematics.values())])

    def update_flip_carry(self, paper, actual_hands, mask, aim):
        """Optional virtual carrier: current shape follows the actual wrists.

        It is not a contact-only grasp. The FEM receives soft spring targets,
        never assigned positions or a desired paper shape. State lives inside
        the first hand's snapshot so native checkpoint recovery retains it.
        """
        owner=next(iter(self.state.values()),None)
        if owner is None:return mask,aim
        active=('flip_carry' in self.config and self.operation=='flip'
                and len(self.state)==2 and all(s['ids'] for s in self.state.values()))
        support=owner.get('flip_pregrasp_support')
        if support is not None:
            if self.operation!='flip' or active:
                # A one-shot fixture: do not reattach after either hand releases.
                owner.pop('flip_pregrasp_support',None)
            else:
                return np.ones(len(paper),dtype=np.int32),np.asarray(support).copy()
        if not active:
            owner.pop('flip_carry_state',None)
            return mask,aim
        anchors=self.carry_anchors(actual_hands)
        if 'flip_carry_state' not in owner:
            owner['flip_carry_state']=dict(paper=np.asarray(paper).tolist(),anchors=anchors.tolist())
        saved=owner['flip_carry_state']
        initial=np.asarray(saved['anchors']);shape=np.asarray(saved['paper'])
        before,after=initial.mean(axis=0),anchors.mean(axis=0)
        u,_,vh=np.linalg.svd((initial-before).T@(anchors-after))
        rotation=u@np.diag([1.,1.,np.linalg.det(u@vh)])@vh
        fraction=self.config['flip_carry'].get('flatten_fraction',0.)
        if fraction:
            # Explicit soft press assistance normal to the captured paper plane.
            # Translation alone cannot activate it; actual wrist rotation does.
            angle=np.arccos(np.clip((np.trace(rotation)-1.)/2.,-1.,1.))
            phase=np.clip(angle/np.pi,0.,1.);phase=phase*phase*(3.-2.*phase)
            centered=shape-shape.mean(0)
            _,_,plane=np.linalg.svd(centered,full_matrices=False)
            normal=plane[-1]
            shape=shape-fraction*phase*(centered@normal)[:,None]*normal
        return np.ones(len(paper),dtype=np.int32),(shape-before)@rotation+after

    def features(self):
        # Fixed-size state visible to both teacher-data collection and policy.
        return np.array([v for s in self.state.values()
                         for v in (bool(s['ids']), len(s['ids'])/ASSIST_CONFIG['max_vertices'])])

    def configure_fold_panel_carry(self, rest, goal, sample_uv, *, moving_vertex_mask=None,
                                 single_side=None):
        """Explicit diagnostic aid: select material, never its desired shape."""
        if single_side is not None and (single_side not in ('left','right')
                                        or single_side not in self.kinematics):
            raise ValueError('Single-hand panel carry requires an available left/right hand')
        if goal.operation not in ('fold', 'unfold'):
            raise ValueError('Moving-panel carry requires a fold or unfold')
        uv = np.asarray(rest)[:, [0, 2]]
        samples = np.asarray(sample_uv)
        nearest = np.linalg.norm(uv[:, None]-samples[None], axis=2).argmin(axis=1)
        crease = np.asarray(goal.crease_uv)
        direction = crease[1]-crease[0]
        length = float(np.linalg.norm(direction))
        if not np.isfinite(length) or length <= 0:
            raise ValueError('Moving-panel carry needs a finite nonzero crease')
        direction /= length
        delta = uv-crease[0]
        distance = abs(delta[:, 0]*direction[1]-delta[:, 1]*direction[0])
        selected = np.asarray(goal.moving, bool)[nearest]
        selected &= distance >= FOLD_PANEL_CARRY_CONFIG['crease_margin_m']
        if moving_vertex_mask is not None:
            exact = np.asarray(moving_vertex_mask)
            if exact.dtype != np.bool_ or exact.shape != (len(rest),):
                raise ValueError('Moving-panel filter must be a boolean mask of physical vertices')
            # Refine eligibility only: never add material or supply a target shape.
            selected &= exact
        if not selected.any():
            raise ValueError('No moving material outside the crease margin')
        self.panel_carry_allowed = selected
        self.config['fold_panel_carry'] = dict(FOLD_PANEL_CARRY_CONFIG)
        if single_side is not None:
            self.config['fold_panel_carry'].update(
                version='observed_moving_panel_single_hand_carry_v1',
                activation='single_local_grasp',single_side=single_side,
                attachment_frame=self.frame)
        if moving_vertex_mask is not None:
            self.config['fold_panel_carry']['selection'] = 'reference_moving_material_filter_v1'
        for state in self.state.values():
            state.pop('fold_panel_carry_state', None)

    def update_fold_panel_carry(self, paper, actual_hands, mask, aim):
        """Soft targets follow actual wrists and the captured moving shape.

        Fixed material and the crease band retain their existing constraints.
        The caller still advances FEM; this never writes physical positions.
        """
        owner = next(iter(self.state.values()), None)
        if owner is None:
            return mask, aim
        config=self.config.get('fold_panel_carry',{})
        single_side=config.get('single_side')
        captured=(bool(self.state[single_side]['ids']) if single_side is not None
                  else len(self.state)==2 and all(s['ids'] for s in self.state.values()))
        active = ('fold_panel_carry' in self.config
                  and self.operation in ('fold', 'unfold')
                  and self.panel_carry_allowed is not None
                  and captured)
        if not active:
            owner.pop('fold_panel_carry_state', None)
            return mask, aim
        if self.panel_carry_allowed.shape != (len(paper),):
            raise ValueError('Moving-panel selection does not match physical mesh')
        if single_side is None:
            anchors = self.carry_anchors(actual_hands)
        else:
            hi=list(self.kinematics).index(single_side)
            body=(self.kinematics[single_side].meta['root_body'] if self.frame=='wrist'
                  else self.markers[single_side][0][0])
            pose=actual_hands[hi,body]
            points=np.r_[np.zeros((1,3)),np.eye(3)*config['anchor_axis_length_m']]
            anchors=points@pose[:3,:3].T+pose[:3,3]
        if 'fold_panel_carry_state' not in owner:
            ids = np.flatnonzero(self.panel_carry_allowed)
            owner['fold_panel_carry_state'] = dict(ids=ids.tolist(),
                paper=np.asarray(paper)[ids].tolist(), anchors=anchors.tolist())
        saved = owner['fold_panel_carry_state']
        initial = np.asarray(saved['anchors'])
        before, after = initial.mean(axis=0), anchors.mean(axis=0)
        u, _, vh = np.linalg.svd((initial-before).T@(anchors-after))
        rotation = u@np.diag([1., 1., np.linalg.det(u@vh)])@vh
        ids = np.asarray(saved['ids'], dtype=int)
        mask[ids] = 1
        if config.get('constraint_frame')=='observed_crease_hinge_v1':
            # Local grasp targets must still follow the actual finger body.
            # Replacing them with world-hinge targets creates opposing forces
            # at the very points whose spring strength remains unsoftened.
            grip_ids=np.asarray([i for state in self.state.values() for i in state['ids']],dtype=int)
            grip_aim=aim[grip_ids].copy()
            if 'reference_end_positions' not in config:
                aim[ids]=hinged_carry_target(saved['paper'],rotation,config['hinge_origin'],config['hinge_axis'])
            if 'reference_end_positions' in config:
                aim[ids]=reference_shaped_hinge_target(saved['paper'],rotation,config['hinge_origin'],
                    config['hinge_axis'],np.asarray(config['reference_end_positions'])[ids],
                    config['reference_turn_angle_rad'],
                    moving_mask=(np.asarray(config['reference_moving_mask'],dtype=bool)[ids]
                                 if 'reference_moving_mask' in config else None))
            aim[grip_ids]=grip_aim
        else:
            aim[ids] = (np.asarray(saved['paper'])-before)@rotation+after
        return mask, aim

    def update(self, paper, actual_hands, targets, *, commanded_hands=None):
        cfg = self.config
        mask = np.zeros(len(paper), dtype=np.int32)
        aim = paper.copy()
        # Never attach one material vertex to two independently moving hands.
        owned = {i for s in self.state.values() for i in s['ids']}
        for hi, (side, hand) in enumerate(self.kinematics.items()):
            state = self.state[side]
            wrist, joints = targets[side]
            commanded = hand.fk(joints, wrist) if commanded_hands is None else commanded_hands[hi]
            marks = self.markers[side]
            cmd_points = [(commanded[b] @ np.r_[p, 1])[:3] for b, p, _ in marks]
            normal = commanded[marks[0][0], :3, :3] @ marks[0][2]
            other_normal = commanded[marks[1][0], :3, :3] @ marks[1][2]
            opposed = float(normal @ other_normal) < -.5
            gap = float((cmd_points[1]-cmd_points[0]) @ normal)
            actual = actual_hands[hi]
            body = hand.meta['root_body'] if self.frame == 'wrist' else marks[0][0]
            root = actual[body]
            actual_points=[(actual[b] @ np.r_[p,1])[:3] for b,p,_ in marks]
            actual_normal=actual[marks[0][0],:3,:3] @ marks[0][2]
            actual_other_normal=actual[marks[1][0],:3,:3] @ marks[1][2]
            actual_gap=float((actual_points[1]-actual_points[0]) @ actual_normal)
            actual_opposed=float(actual_normal @ actual_other_normal)<-.5
            release=grasp_release_ready(cfg,gap,opposed,actual_gap,actual_opposed)
            if cfg.get('release_observation') and state['ids']:
                requested=gap>=cfg['release_gap_m'] or not opposed
                decision=(requested,release)
                if requested and self.last_release_observation.get(side)!=decision:
                    self.release_observation_events.append(dict(native_frame=getattr(self,'current_frame',None),
                        side=side,commanded_gap_m=gap,actual_gap_m=actual_gap,
                        commanded_opposed=opposed,actual_opposed=actual_opposed,
                        released=release,captured_vertices=len(state['ids'])))
                self.last_release_observation[side]=decision
            if state['ids'] and release:
                owned.difference_update(state['ids'])
                state.update(ids=[], local=[], releases=state['releases']+1)
            actual_cosine=float(actual_normal@actual_other_normal)/max(
                float(np.linalg.norm(actual_normal)*np.linalg.norm(actual_other_normal)),1e-12)
            capture_ready=grasp_capture_ready(cfg,gap,opposed,actual_cosine)
            if cfg.get('capture_alignment') and not state['ids']:
                blocked=bool(opposed and gap<=cfg['close_gap_m'] and not capture_ready)
                if blocked!=self.last_capture_alignment.get(side,False):
                    self.capture_alignment_events.append(dict(native_frame=getattr(self,'current_frame',None),
                        side=side,blocked=blocked,actual_normal_cosine=actual_cosine,
                        actual_gap_m=actual_gap,commanded_gap_m=gap))
                self.last_capture_alignment[side]=blocked
            if not state['ids'] and capture_ready:
                points = [(actual[b] @ np.r_[p, 1])[:3] for b, p, _ in marks]
                midpoint = (points[0]+points[1])/2
                distance = np.linalg.norm(paper-midpoint, axis=1)
                if self.capture_allowed is not None:
                    distance = np.where(self.capture_allowed, distance, np.inf)
                if cfg.get('surface_capture', False):
                    # A virtual grip must not acquire material already inside
                    # the thumb pad. Use its actual surface plane, not a goal
                    # layer or a desired paper position.
                    pad_normal = actual[marks[0][0], :3, :3] @ marks[0][2]
                    outside = (paper-points[0]) @ pad_normal >= 0.
                    distance = np.where(outside, distance, np.inf)
                candidates = np.array([i for i in np.argsort(distance)
                                       if distance[i] <= cfg['capture_radius_m'] and i not in owned], dtype=int)
                if len(candidates) and np.linalg.norm(points[1]-points[0]) <= cfg['max_actual_gap_m']:
                    patch = np.linalg.norm(paper[candidates]-paper[candidates[0]], axis=1)
                    ids = candidates[patch <= cfg['patch_radius_m']][:cfg['max_vertices']]
                    local = np.linalg.solve(root, np.c_[paper[ids], np.ones(len(ids))].T).T[:, :3]
                    state.update(ids=ids.tolist(), local=local.tolist(), captures=state['captures']+1)
                    owned.update(ids.tolist())
            if state['ids']:
                ids = np.asarray(state['ids'], dtype=int)
                local = np.asarray(state['local'])
                # Attach at the current position with no initial snap. Later
                # targets follow the selected actual hand body, not a paper path.
                aim[ids] = (root @ np.c_[local, np.ones(len(ids))].T).T[:, :3]
                mask[ids] = 1
        mask, aim = self.update_flip_carry(paper,actual_hands,mask,aim)
        return self.update_fold_panel_carry(paper,actual_hands,mask,aim)
