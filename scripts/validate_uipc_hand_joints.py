"""Official full-hand articulation and optional supported-paper screen.

Options compare position constraints with explicit saturated PD joint torques,
and fixed wrists with soft transform driven floating wrists. This is an
isolated actuator check, not a complete hand-paper environment.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from uipc import Animation, Engine, Logger, Scene, Timer, World, builtin, view
from uipc.constitution import (
    AffineBodyConstitution,
    AffineBodyDrivingRevoluteJoint,
    AffineBodyRevoluteJoint,
    AffineBodyRevoluteJointExternalForce,
    AffineBodyRevoluteJointLimit,
    SoftTransformConstraint,
)
from uipc.geometry import affine_body, label_surface, trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fold_env.hand_control import (joint_mass_matrix, stable_pd,
                                   bounded_native_servo, update_native_servo_torque,
                                   NATIVE_SERVO_VERSION)


def main(argv=None, *, environment_factory=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--grasp-plan")
    parser.add_argument("--initial-hand-x-offset", type=float, default=0.)
    parser.add_argument("--initial-hand-z-offset", type=float, default=0.)
    parser.add_argument("--initial-hand-yaw-degrees", type=float, default=0.,
                        help="Fresh-scene wrist orientation perturbation for closed-loop evaluation")
    parser.add_argument("--dump-state", action="store_true")
    parser.add_argument("--solver-log", action="store_true", help="Enable native solver diagnostics without changing physics")
    parser.add_argument("--solver-timers", action="store_true", help="Write per-frame native timing trees for diagnosis")
    parser.add_argument("--dump-linear-system", action="store_true", help="Export actual Newton matrices for offline solver comparisons")
    parser.add_argument("--interaction-smoke", action="store_true")
    parser.add_argument("--interaction-smoke-steps", type=int, default=5)
    parser.add_argument("--interaction-recovery-smoke", action="store_true")
    parser.add_argument(
        "--resume-from",
        help="Copy and recover a native checkpoint into a new output directory",
    )
    parser.add_argument(
        "--compare-linear-tolerance",
        action="store_true",
        help="Permit only linear tolerance to change on recovery for a solver comparison",
    )
    parser.add_argument("--closure-plan")
    parser.add_argument("--fold-test", action="store_true")
    parser.add_argument("--fold-release-first", action="store_true")
    parser.add_argument("--fold-press-plan", help="JSON of geometry-screened left fingertip press targets")
    parser.add_argument("--fold-time-scale", type=float, default=1.0)
    parser.add_argument("--compare-preconditioner", action="store_true")
    parser.add_argument("--compare-iteration-budget", action="store_true")
    parser.add_argument("--compare-linear-solver", action="store_true")
    parser.add_argument("--compare-contact-distance", action="store_true")
    parser.add_argument("--compare-controller-gains", action="store_true")
    parser.add_argument("--contact-distance", type=float, default=0.00002)
    parser.add_argument('--collision-method', choices=('info_stackless_bvh', 'info_stackless_bvh_v0',
                        'stackless_bvh', 'linear_bvh'), default='info_stackless_bvh',
                        help='Native collision candidate search; normal contact constraints stay enabled')
    parser.add_argument(
        "--linear-solver", choices=("fused_pcg", "linear_pcg", "dense_cholesky"), default="fused_pcg"
    )
    parser.add_argument("--lift-height", type=float, default=0.02)
    parser.add_argument("--base-inertia-compensation", action="store_true")
    parser.add_argument("--press", action="store_true")
    parser.add_argument("--press-depth", type=float, default=0.029)
    parser.add_argument("--paper", action="store_true")
    parser.add_argument('--hand-floor',action='store_true',
                        help='Physical floor 30 cm below the suspended paper; collides with both hands')
    parser.add_argument("--paper-mesh", help="Fixed flat material mesh NPZ; does not initialize plastic creases")
    parser.add_argument("--contact-scene", action="store_true")
    parser.add_argument("--torque-control", action="store_true")
    parser.add_argument("--gravity-compensation", action="store_true")
    parser.add_argument("--stable-pd", action="store_true")
    parser.add_argument("--native-servo", action="store_true",
                        help="Experimental effort-bounded native implicit joint servo")
    parser.add_argument('--native-servo-version', default=NATIVE_SERVO_VERSION,
                        choices=(NATIVE_SERVO_VERSION,))
    parser.add_argument('--native-servo-effort-only', action='store_true',
                        help='Keep native effort budget without the extra unloaded correction-speed estimate')
    parser.add_argument("--floating-wrist", action="store_true")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument(
        "--stop-after",
        type=int,
        help="Run a diagnostic prefix without changing motion timing",
    )
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--fem-preconditioner", choices=("diag", "mas"), default="mas")
    parser.add_argument("--max-newton-iterations", type=int, default=200)
    parser.add_argument("--joint-strength", type=float, default=1e8)
    parser.add_argument('--hand-affine-stiffness', type=float, default=1e8,
                        help='Affine orthogonality penalty kappa for hand bodies, not a calibrated Young modulus')
    parser.add_argument('--hand-affine-acceptance-limit', type=float, default=.01,
                        help='Recorded observation acceptance policy; does not alter the hand constitution')
    parser.add_argument('--hand-proxy-affine-acceptance-limit',type=float,
                        help='Optional bounded acceptance for explicitly meshless joint proxies only; no change to forces or surface limits')
    parser.add_argument('--hand-proxy-affine-stiffness', type=float,
                        help='Optional kappa for meshless hand joint proxies; surface bodies keep hand-affine-stiffness')
    parser.add_argument('--hand-paper-friction',type=float,
                        help='Optional tangential coefficient; does not disable normal hand-paper collisions')
    parser.add_argument('--hand-paper-resistance',type=float,default=1e8,
                        help='Positive hand-paper normal barrier resistance; collisions remain enabled')
    parser.add_argument("--contact-eval-scale", type=float, default=1e-16)
    parser.add_argument("--velocity-tol", type=float, default=0.001)
    parser.add_argument('--affine-rate-tol', type=float,
                        help='Explicit Newton affine-increment convergence tolerance; omitted retains backend default')
    parser.add_argument("--solver-mode",choices=('full_newton','semi_implicit'),default='full_newton',
                        help="Use full Newton or the backend's native cumulative-step termination")
    parser.add_argument("--friction-velocity-threshold", type=float, default=0.01,
                        help="IPC friction smoothing transition speed in m/s; not the friction coefficient")
    parser.add_argument("--linear-tol", type=float, default=0.001)
    parser.add_argument("--kp", type=float, default=0.01)
    parser.add_argument("--kd", type=float, default=0.0002)
    parser.add_argument("--left-kp", type=float, help="Fixed left-hand gain override; right hand retains kp")
    parser.add_argument("--left-kd", type=float, help="Fixed left-hand damping override; right hand retains kd")
    parser.add_argument("--ki", type=float, default=0.0,
                        help="Bounded integral torque gain; 0 preserves the original PD controller")
    parser.add_argument("--output-dir", default="outputs/validation/uipc_hand_joints")
    parser.add_argument('--grasp-assist', action='store_true',
                        help='External local paper attachment on pinch; shared by teacher and policy')
    parser.add_argument('--grasp-assist-frame', choices=('wrist', 'thumb'), default='wrist')
    parser.add_argument('--assist-capture-radius-m', type=float,
                        help='Explicit local virtual-grip radius override; default retains the baseline configuration')
    parser.add_argument('--grasp-assist-contact-mode', choices=('full', 'virtual_thumb', 'virtual_pinch', 'virtual_hand'), default='full')
    parser.add_argument('--assist-material-selection', action='store_true', help='Explicit moving-material layer selection for assisted grasps')
    parser.add_argument('--flip-carry-assist', action='store_true', help='Explicit two-wrist soft carrier of the observed shape during whole-sheet flips')
    parser.add_argument('--support-assist', action='store_true')
    parser.add_argument('--support-max-vertices', type=int, default=12,
                        help='Fixture capacity; larger multi-work configurations are recorded explicitly')
    parser.add_argument('--assist-release-seconds', type=float, default=0., help='Fade released soft constraints over this duration; 0 preserves immediate release')
    parser.add_argument('--preserve-grip-release-strength',action='store_true',
                        help='Keep fingertip stiffness multiplier through the existing soft-constraint release fade')
    parser.add_argument('--paper-drag-rate', type=float, default=0., help='Optional passive mass-proportional paper drag in inverse seconds')
    parser.add_argument('--paper-drag-mode', choices=('always','unheld_only','unheld_release_clear','unheld_release_step'), default='always')
    parser.add_argument('--paper-held-drag-rate', type=float, default=0.,
                        help='Passive drag during grasp and optional contact-aware release')
    parser.add_argument('--paper-score-pattern', help='Optional material crease-pattern JSON for a pre-scored, stiff-panel sheet')
    parser.add_argument('--paper-assist-stiffness', type=float,
                        help='Physical N/m per attached vertex; normalizes native mass-weighted constraints')
    args = parser.parse_args(argv)
    if args.hand_floor and not args.paper:
        parser.error('Physical hand floor requires the hand-paper scene')
    if not np.isfinite(args.hand_affine_stiffness) or args.hand_affine_stiffness <= 0:
        parser.error('Hand affine stiffness must be finite and positive')
    if args.hand_proxy_affine_stiffness is not None and (
            not np.isfinite(args.hand_proxy_affine_stiffness) or args.hand_proxy_affine_stiffness <= 0):
        parser.error('Hand proxy affine stiffness must be finite and positive')
    if args.hand_paper_friction is not None and (
            not args.paper or not np.isfinite(args.hand_paper_friction) or args.hand_paper_friction < 0):
        parser.error('Hand-paper friction requires paper and a finite nonnegative coefficient')
    if not np.isfinite(args.hand_paper_resistance) or args.hand_paper_resistance<=0:
        parser.error('Hand-paper normal resistance must be positive and finite')
    if args.grasp_assist and (not args.paper or environment_factory is None):
        parser.error('--grasp-assist requires the shared hand/paper action environment')
    if args.assist_capture_radius_m is not None and (
            not args.grasp_assist or not np.isfinite(args.assist_capture_radius_m)
            or not 0 < args.assist_capture_radius_m <= .04):
        parser.error('Explicit assisted capture radius must be in (0, 0.04] meters')
    if args.grasp_assist_contact_mode != 'full' and not args.grasp_assist:
        parser.error('Virtual hand contact requires grasp assistance')
    if args.support_assist and not args.grasp_assist:
        parser.error('Support assistance requires the shared grasp-assist environment')
    if args.flip_carry_assist and not args.grasp_assist:
        parser.error('Flip carry assistance requires the shared grasp-assist environment')
    if (not np.isfinite(args.assist_release_seconds) or not 0 <= args.assist_release_seconds <= 1
            or (args.assist_release_seconds and not args.grasp_assist)):
        parser.error('Soft release needs grasp assistance and a duration between 0 and 1 second')
    if (not np.isfinite(args.paper_drag_rate) or args.paper_drag_rate < 0
            or (args.paper_drag_rate and not args.grasp_assist)):
        parser.error('Paper drag needs an assisted scene and a finite nonnegative rate')
    if (not np.isfinite(args.paper_held_drag_rate) or args.paper_held_drag_rate < 0
            or (args.paper_held_drag_rate and (not args.grasp_assist or args.paper_drag_mode not in ('unheld_only','unheld_release_clear','unheld_release_step')))):
        parser.error('Held drag requires grasp assistance, an unheld damping mode, and a finite nonnegative rate')
    if args.paper_score_pattern and not args.grasp_assist:
        parser.error('Scored paper requires the explicitly assisted environment')
    if args.paper_assist_stiffness is not None and (
            not args.grasp_assist or not np.isfinite(args.paper_assist_stiffness) or args.paper_assist_stiffness <= 0):
        parser.error('Paper assist stiffness requires assistance and a finite positive stiffness')
    for gain in (args.left_kp,args.left_kd):
        if gain is not None and (not np.isfinite(gain) or gain<=0):
            parser.error('Hand-specific PD gains must be finite and positive')
    if args.native_servo and (not args.torque_control or args.ki or args.kp<=0 or args.kd<=0):
        parser.error('--native-servo requires torque control, positive kp/kd and ki=0')
    if args.native_servo_effort_only and not args.native_servo:
        parser.error('--native-servo-effort-only requires --native-servo')
    if not np.isfinite(args.contact_distance) or args.contact_distance <= 0:
        parser.error("--contact-distance must be finite and positive")
    if not np.isfinite(args.friction_velocity_threshold) or args.friction_velocity_threshold <= 0:
        parser.error("--friction-velocity-threshold must be finite and positive")
    if args.interaction_smoke_steps <= 0:
        parser.error("interaction-smoke-steps must be positive")
    if args.fold_time_scale <= 0:
        parser.error("--fold-time-scale must be positive")
    if args.fold_test and (
        not args.closure_plan
        or abs(args.steps * args.dt - (5 + 11 * args.fold_time_scale)) > 1e-12
    ):
        parser.error("--fold-test duration must be 5 + 11 * fold-time-scale seconds")
    if args.stop_after is not None and not 0 < args.stop_after <= args.steps:
        parser.error("--stop-after must be between 1 and --steps")
    if args.closure_plan and not (args.grasp_plan and args.torque_control):
        parser.error(
            "--closure-plan requires --grasp-plan and effort-bounded torque control"
        )
    if args.lift_height <= 0:
        parser.error("--lift-height must be positive")
    if not np.isfinite(args.hand_affine_acceptance_limit) or args.hand_affine_acceptance_limit <= 0:
        parser.error('Hand affine acceptance limit must be finite and positive')
    if args.hand_proxy_affine_acceptance_limit is not None and (
            not np.isfinite(args.hand_proxy_affine_acceptance_limit) or
            not args.hand_affine_acceptance_limit<=args.hand_proxy_affine_acceptance_limit<=.05):
        parser.error('Meshless proxy acceptance must be between surface limit and .05')
    if args.steps <= 0 or args.dt <= 0 or args.kp < 0 or args.kd < 0 or not np.isfinite(args.ki) or args.ki < 0:
        parser.error("steps/dt must be positive and gains nonnegative")
    if args.grasp_plan and (args.press or not (args.paper and args.floating_wrist)):
        parser.error("--grasp-plan requires paper/floating wrist and excludes --press")
    if args.base_inertia_compensation and not (
        args.grasp_plan
        and args.torque_control
        and args.stable_pd
        and args.gravity_compensation
    ):
        parser.error(
            "--base-inertia-compensation requires grasp plan, stable torque PD and gravity compensation"
        )
    if args.grasp_plan:
        path_audit = json.loads(
            (ROOT / args.grasp_plan / "path_audit.json").read_text()
        )
        if not path_audit["passed"]:
            parser.error("Grasp path has not passed the flat-paper geometric screen")
    contacts_enabled = bool(args.press or args.grasp_plan)
    if args.press and not (args.paper and args.floating_wrist):
        parser.error("--press requires --paper and --floating-wrist")
    if args.paper and not args.contact_scene:
        parser.error("--paper requires --contact-scene")
    out = ROOT / args.output_dir
    resume = None
    if args.resume_from:
        source = (ROOT / args.resume_from).resolve()
        if out.exists():
            parser.error("Resume requires a fresh output directory")
        resume = json.loads((source / "checkpoint.json").read_text())
        if not resume["args"].get("dump_state"):
            parser.error("Source has no native state dump")
        # A new closure schedule may reuse an identical approach prefix; checked below.
        exempt = {
            "solver_log",
            "solver_timers",
            "dump_linear_system",
            "output_dir",
            "resume_from",
            "dump_state",
            "stop_after",
            "closure_plan",
            "steps",
            "compare_linear_tolerance",
            "fold_test",
            "fold_time_scale",
            "fold_release_first",
            "fold_press_plan",
            "compare_preconditioner",
            "compare_iteration_budget",
            "compare_linear_solver",
            "compare_contact_distance",
            "compare_controller_gains",
            "interaction_smoke",
            "interaction_smoke_steps",
            "interaction_recovery_smoke",
        }
        if args.compare_linear_solver:
            exempt.add("linear_solver")
        if args.compare_contact_distance:
            exempt.add("contact_distance")
        if args.compare_controller_gains:
            exempt.update({"kp", "kd"})
        if args.compare_linear_tolerance:
            exempt.add("linear_tol")
        if args.compare_iteration_budget:
            if args.max_newton_iterations < resume["args"]["max_newton_iterations"]:
                parser.error("Iteration-budget comparison may only increase the cap")
            exempt.add("max_newton_iterations")
        if args.compare_preconditioner:
            exempt.add("fem_preconditioner")
        for key, value in vars(args).items():
            if key not in exempt and value != resume["args"].get(
                key, {"linear_solver": "fused_pcg", "contact_distance": 0.00002,
                      "collision_method": "info_stackless_bvh",
                      "friction_velocity_threshold": 0.01,"solver_mode":"full_newton","ki":0.0,
                      "hand_affine_stiffness": 1e8, "hand_floor": False,
                      "grasp_assist": False, "grasp_assist_frame": "wrist",
                      "grasp_assist_contact_mode": "full", "support_assist": False, "assist_release_seconds": 0., "paper_drag_rate": 0., "paper_drag_mode": "always", "paper_held_drag_rate": 0.}.get(key)
            ):
                if key == "grasp_plan" and value and resume["args"].get(key):
                    identical = all(
                        json.loads((ROOT / value / name).read_text())
                        == json.loads((ROOT / resume["args"][key] / name).read_text())
                        for name in ("left.json", "right.json", "path_audit.json")
                    )
                    if identical:
                        continue
                parser.error(f"Resume physics/config mismatch: {key}")
        start_frame = len(resume["samples"])
        if (
            not 0
            < start_frame
            < (args.stop_after or args.steps) + (environment_factory is not None)
        ):
            parser.error("Resume must advance beyond a nonempty checkpoint")
        if resume["samples"][-1]["frame"] != start_frame:
            parser.error("Invalid checkpoint sample sequence")
        if not all(x["solver"]["converged"] for x in resume["samples"]):
            parser.error("Cannot resume failed solver history")
        with np.load(source / "checkpoint_trajectory.npz") as archive:
            resume["trajectories"] = {key: list(archive[key]) for key in archive.files}
        if any(len(v) != start_frame for v in resume["trajectories"].values()):
            parser.error(
                "Checkpoint trajectory/sample lengths differ; retry after writer completes"
            )
        if args.paper:
            with np.load(source / "checkpoint_paper_trajectory.npz") as archive:
                resume["paper_states"] = list(archive["positions"])
            if len(resume["paper_states"]) != start_frame + 1:
                parser.error("Checkpoint paper/sample lengths differ")
        # The source remains untouched, including when it belongs to a running job.
        shutil.copytree(source / "workspace" / "dump", out / "workspace" / "dump")
    out.mkdir(parents=True, exist_ok=True)
    Logger.set_level(Logger.Level.Info if args.solver_log else Logger.Level.Warn)
    engine = Engine("cuda", str(out / "workspace"))
    world = World(engine)
    cfg = Scene.default_config()
    if args.dump_linear_system:
        cfg["extras"]["debug"]["dump_linear_system"] = 1
    cfg["dt"] = args.dt
    cfg["gravity"] = [[0.0], [-9.81 if args.paper else 0.0], [0.0]]
    cfg["contact"]["enable"] = args.contact_scene
    cfg["contact"]["d_hat"] = args.contact_distance
    cfg["contact"]["eps_velocity"] = args.friction_velocity_threshold
    cfg["contact"]["adaptive"]["kappa_eval_scale"] = args.contact_eval_scale
    cfg['collision_detection']['method'] = args.collision_method
    cfg["newton"]["semi_implicit"]["enable"] = int(args.solver_mode=='semi_implicit')
    cfg["newton"]["max_iter"] = args.max_newton_iterations
    cfg["newton"]["velocity_tol"] = args.velocity_tol
    if args.affine_rate_tol is not None:
        if not np.isfinite(args.affine_rate_tol) or not 0 < args.affine_rate_tol <= .2:
            raise ValueError('Affine-rate tolerance must be finite and in (0, .2]')
        cfg["newton"]["transrate_tol"] = args.affine_rate_tol
    cfg["linear_system"]["solver"] = args.linear_solver
    cfg["linear_system"]["tol_rate"] = args.linear_tol
    cfg["linear_system"]["fem_preconditioner"] = args.fem_preconditioner
    scene = Scene(cfg)
    hands = []
    hand_body_names = {}
    grasp_motions = {}
    base_transforms = {}
    contact_exclusions = []
    all_hand_contacts = []
    virtual_thumb_contacts = []
    scene.contact_tabular().default_model(0.6, 1e8)
    for side in ("left", "right"):
        source = ROOT / "outputs/validation/sharpa_dynamics" / side
        meta = json.loads(source.with_suffix(".json").read_text())
        hand_body_names[side] = [b["name"] for b in meta["bodies"]]
        data = dict(np.load(source.with_suffix(".npz")))
        base = np.eye(4)
        if args.contact_scene:
            # Same palm-down, inward-facing pose as the Newton scene, now Y-up.
            sign = 1 if side == "left" else -1
            base[:3, :3] = np.array([[0, 0, sign], [-1, 0, 0], [0, -sign, 0]])
            base[:3, 3] = [-sign * 0.325, 0.04, 0]
            offset = np.array([args.initial_hand_x_offset, 0., args.initial_hand_z_offset])
            if not np.isfinite(offset).all() or np.max(abs(offset)) > .03:
                raise ValueError('Initial hand position variation must be finite and within 3 cm')
            base[:3, 3] += offset
            yaw=float(args.initial_hand_yaw_degrees)
            if not np.isfinite(yaw) or abs(yaw)>15:
                raise ValueError('Initial wrist yaw must be finite and within 15 degrees')
            angle=np.deg2rad(yaw)
            rotation=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
            base[:3,:3]=rotation@base[:3,:3]
            for i in range(len(meta["bodies"])):
                data[f"body{i}_transform"] = base @ data[f"body{i}_transform"]
            for joint in meta["joints"]:
                joint["origin_world"] = (base @ np.r_[joint["origin_world"], 1])[
                    :3
                ].tolist()
                joint["axis_world"] = (
                    base[:3, :3] @ np.asarray(joint["axis_world"])
                ).tolist()
        base_transforms[side] = base.tolist()
        motion = None
        if args.grasp_plan:
            from fold_env.grasp_motion import GraspApproach

            plan = json.loads((ROOT / args.grasp_plan / f"{side}.json").read_text())
            if not plan["passed"]:
                raise RuntimeError("Cannot execute failed kinematic candidate")
            motion = GraspApproach(
                side,
                data[f"body{meta['root_body']}_transform"],
                np.array(plan["wrist_transform"]),
                np.array(plan["joint_positions"]),
            )
            if args.closure_plan:
                from fold_env.grasp_motion import GraspLift

                closure = json.loads(
                    (ROOT / args.closure_plan / f"{side}.json").read_text()
                )
                if (
                    not closure["passed"]
                    or not np.allclose(
                        closure["open_joint_positions"], plan["joint_positions"]
                    )
                    or not np.allclose(
                        closure["wrist_transform"], plan["wrist_transform"]
                    )
                ):
                    raise ValueError(
                        "Closure plan does not match the approved approach"
                    )
                from fold_env.grasp_motion import GraspFold

                motion_type = GraspFold if args.fold_test else GraspLift
                motion = motion_type(
                    side,
                    data[f"body{meta['root_body']}_transform"],
                    np.array(plan["wrist_transform"]),
                    np.array(plan["joint_positions"]),
                    np.array(closure["closed_joint_positions"]),
                    args.lift_height,
                    **(
                        {
                            "time_scale": args.fold_time_scale,
                            "release_first": args.fold_release_first,
                            "press_plan": json.loads((ROOT / args.fold_press_plan).read_text()) if args.fold_press_plan else None,
                        }
                        if args.fold_test
                        else {}
                    ),
                )
            grasp_motions[side] = motion
            if resume is not None:
                old = GraspApproach(
                    side,
                    data[f"body{meta['root_body']}_transform"],
                    np.array(plan["wrist_transform"]),
                    np.array(plan["joint_positions"]),
                )
                if resume["args"].get("closure_plan"):
                    from fold_env.grasp_motion import GraspLift

                    old_plan = json.loads(
                        (
                            ROOT / resume["args"]["closure_plan"] / f"{side}.json"
                        ).read_text()
                    )
                    from fold_env.grasp_motion import GraspFold

                    old_type = (
                        GraspFold if resume["args"].get("fold_test") else GraspLift
                    )
                    old = old_type(
                        side,
                        old.wrists[0],
                        old.wrists[-1],
                        old.joints[-1],
                        np.array(old_plan["closed_joint_positions"]),
                        args.lift_height,
                        **(
                            {
                                "time_scale": resume["args"].get(
                                    "fold_time_scale", 1.0
                                ),
                                "release_first": resume["args"].get(
                                    "fold_release_first", False
                                ),
                                "press_plan": json.loads((ROOT / resume["args"]["fold_press_plan"]).read_text()) if resume["args"].get("fold_press_plan") else None,
                            }
                            if resume["args"].get("fold_test")
                            else {}
                        ),
                    )
                for past_frame in range(start_frame + 1):
                    before = old.sample(past_frame / resume["args"]["steps"])
                    after = motion.sample(past_frame / args.steps)
                    if not all(
                        np.allclose(a, b, rtol=0, atol=1e-12)
                        for a, b in zip(before, after)
                    ):
                        raise ValueError(
                            "Resume changes the already executed motion prefix"
                        )
        elif resume is not None and args.steps != resume["args"]["steps"]:
            raise ValueError("Resume cannot retime non-grasp motion")
        contacts = [
            scene.contact_tabular().create(side + b["name"]) for b in meta["bodies"]
        ]
        all_hand_contacts.extend(contacts)
        if args.grasp_assist_contact_mode == 'virtual_hand':
            virtual_thumb_contacts.extend(contacts)
        elif args.grasp_assist_contact_mode in ('virtual_thumb', 'virtual_pinch'):
            excluded_tips = (('_thumb_DP', '_index_DP') if args.grasp_assist_contact_mode == 'virtual_pinch'
                             else ('_thumb_DP',))
            virtual_thumb_contacts.extend(c for c, b in zip(contacts, meta['bodies'])
                                          if b['name'].endswith(excluded_tips))
        if args.contact_scene:
            from fold_env.hand_contacts import official_contact_exclusions

            pairs, provenance = official_contact_exclusions(meta)
            for parent, child in pairs:
                scene.contact_tabular().insert(
                    contacts[child], contacts[parent], 0.6, 1e8, False
                )
                contact_exclusions.append(
                    {
                        "side": side,
                        "bodies": [parent, child],
                        "reason": "official Sharpa MJCF contact exclusion",
                        **provenance,
                    }
                )
        slots = []
        for i, body in enumerate(meta["bodies"]):
            values = {
                k: data[f"body{i}_{k}"]
                for k in (
                    "vertices",
                    "faces",
                    "mass",
                    "center",
                    "inertia",
                    "volume",
                    "transform",
                )
            }
            mass = affine_body.from_rigid_body(
                float(values["mass"]), values["center"], values["inertia"]
            )
            abc = AffineBodyConstitution()
            if len(values["faces"]):
                geo = trimesh(values["vertices"], values["faces"])
                label_surface(geo)
                abc.apply_to(geo, args.hand_affine_stiffness, mass, float(values["volume"]))
            else:
                proxy_stiffness = (args.hand_affine_stiffness if args.hand_proxy_affine_stiffness is None
                                   else args.hand_proxy_affine_stiffness)
                geo = abc.create_proxy(proxy_stiffness, mass, float(values["volume"]))
            contacts[i].apply_to(geo)
            view(geo.transforms())[0] = values["transform"]
            obj = scene.objects().create(side + body["name"])
            if i == meta["root_body"]:
                if args.floating_wrist:
                    SoftTransformConstraint().apply_to(geo, np.array([1e5, 1e5]))
                else:
                    view(geo.instances().find(builtin.is_fixed))[:] = 1
            slot, _ = obj.geometries().create(geo)
            slots.append(slot)
            if i == meta["root_body"] and args.floating_wrist:
                wrist_rest = values["transform"].copy()

                def move_wrist(
                    info: Animation.UpdateInfo, rest=wrist_rest, motion=motion
                ):
                    g = info.geo_slots()[0].geometry()
                    view(g.instances().find(builtin.is_constrained))[:] = 1
                    fraction = min(info.frame() / (args.steps * 0.75), 1.0)
                    target_wrist = rest.copy()
                    theta = 0.05 * fraction
                    c, s = np.cos(theta), np.sin(theta)
                    target_wrist[:3, :3] = (
                        np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ rest[:3, :3]
                    )
                    target_wrist[0, 3] += 0.01 * fraction
                    if args.press:
                        target_wrist = rest.copy()
                        phase = min(info.frame() / args.steps, 1.0)
                        target_wrist[1, 3] -= (
                            args.press_depth * 0.5 * (1 - np.cos(2 * np.pi * phase))
                        )
                    if motion is not None:
                        target_wrist, _ = motion.sample(info.frame() / args.steps)
                    view(g.instances().find(builtin.aim_transform))[0] = target_wrist

                scene.animator().insert(obj, move_wrist)
        joints = meta["joints"]
        n = len(joints)
        p = np.array([j["origin_world"] for j in joints])
        axis = np.array([j["axis_world"] for j in joints])
        geo = AffineBodyRevoluteJoint().create_geometry(
            p,
            p + 0.02 * axis,
            [slots[j["parent"]] for j in joints],
            np.zeros(n, np.int32),
            [slots[j["child"]] for j in joints],
            np.zeros(n, np.int32),
            np.full(n, args.joint_strength),
        )
        if args.torque_control:
            AffineBodyRevoluteJointExternalForce().apply_to(geo, 0.0)
            if args.native_servo:
                AffineBodyDrivingRevoluteJoint().apply_to(geo, 0.0)
        else:
            AffineBodyDrivingRevoluteJoint().apply_to(geo, 1e3)
        lower = np.array([j["lower"] for j in joints])
        upper = np.array([j["upper"] for j in joints])
        AffineBodyRevoluteJointLimit().apply_to(geo, lower, upper, np.full(n, 1e4))
        # Select legal small motions, away from the opposite joint limit.
        target = np.clip(np.full(n, 0.0 if args.press else 0.08), lower, upper)
        if motion is not None:
            _, target = motion.sample(1.0)
            if np.any(target < lower) or np.any(target > upper):
                raise RuntimeError("Grasp joint targets violate official limits")
        obj = scene.objects().create(side + "_joints")
        joint_slot, _ = obj.geometries().create(geo)

        effort = np.array([j["effort"] for j in joints])
        velocity_limit = np.array([j["velocity"] for j in joints])
        control = {
            "previous": np.zeros(n),
            "torque": np.zeros(n),
            "velocity": np.zeros(n),
            "reference": np.zeros(n),
        }
        if args.ki:
            control['integral_torque'] = np.zeros(n)
        if args.native_servo:
            for key in ('drive_aim', 'drive_stiffness', 'drive_feedforward'):
                control[key] = np.zeros(n)
        pair_mass = np.array([float(data[f"body{j['parent']}_mass"])
                              + float(data[f"body{j['child']}_mass"]) for j in joints])

        def animate(
            info: Animation.UpdateInfo,
            target=target,
            effort=effort,
            control=control,
            velocity_limit=velocity_limit,
            slots=slots,
            meta=meta,
            data=data,
            motion=motion,
            lower=lower,
            upper=upper,
            pair_mass=pair_mass,
            kp=args.left_kp if side=='left' and args.left_kp is not None else args.kp,
            kd=args.left_kd if side=='left' and args.left_kd is not None else args.kd,
        ):
            g = info.geo_slots()[0].geometry()
            desired = target * min(info.frame() / (args.steps * 0.75), 1.0)
            if motion is not None:
                _, desired = motion.sample(info.frame() / args.steps)
            if args.torque_control:
                q = np.array(view(g.edges().find("angle"))).reshape(-1)
                velocity = (q - control["previous"]) / args.dt
                # Rate-limit the position request; real velocity is measured separately.
                desired = control["reference"] + np.clip(
                    desired - control["reference"],
                    -velocity_limit * args.dt,
                    velocity_limit * args.dt,
                )
                torque = np.clip(
                    kp * (desired - q) - kd * velocity, -effort, effort
                )
                feedforward = None
                if args.stable_pd or args.native_servo:
                    transforms = np.array(
                        [view(slot.geometry().transforms())[0] for slot in slots]
                    )
                    feedforward = None
                    if args.base_inertia_compensation and motion is not None:
                        acceleration, omega, alpha = motion.base_inertia(
                            info.frame() / args.steps, args.steps * args.dt, args.dt
                        )
                        matrix, feedforward = joint_mass_matrix(
                            meta,
                            data,
                            transforms,
                            np.array(cfg["gravity"]).reshape(3),
                            acceleration,
                            omega,
                            alpha,
                            velocity,
                        )
                    elif args.gravity_compensation:
                        matrix, feedforward = joint_mass_matrix(
                            meta, data, transforms, np.array(cfg["gravity"]).reshape(3)
                        )
                    else:
                        matrix = joint_mass_matrix(meta, data, transforms)
                    torque = stable_pd(
                        q,
                        velocity,
                        desired,
                        matrix,
                        kp,
                        kd,
                        args.dt,
                        effort,
                        feedforward,
                    )
                if args.native_servo:
                    aim, stiffness, external = bounded_native_servo(
                        q, desired, lower, upper, velocity_limit, effort,
                        kp, kd, args.dt, feedforward,
                        effort_only=args.native_servo_effort_only)
                    view(g.edges().find('driving/is_constrained'))[:] = 1
                    view(g.edges().find('driving/strength_ratio')).reshape(-1)[:] = stiffness*args.dt**2/pair_mass
                    view(g.edges().find('aim_angle')).reshape(-1)[:] = aim
                    control.update(drive_aim=aim, drive_stiffness=stiffness,
                                   drive_feedforward=external)
                    torque = external
                if args.ki:
                    # The free-space stable-PD predictor greatly softens tiny
                    # distal links. Integrate persistent tracking error under
                    # contact, with anti-windup at 10% of official joint effort.
                    # This applies real motor torque, not a joint position lock.
                    integral = np.clip(control['integral_torque'] + args.ki * args.dt * (desired-q),
                                       -.1*effort, .1*effort)
                    saturated = (np.abs(torque+integral)>effort) & ((desired-q)*(torque+integral)>0)
                    integral[saturated] = control['integral_torque'][saturated]
                    control['integral_torque'] = integral
                    torque = np.clip(torque+integral, -effort, effort)
                view(g.edges().find("external_torque/is_constrained"))[:] = 1
                view(g.edges().find("external_torque")).reshape(-1)[:] = torque
                control.update(
                    previous=q.copy(),
                    torque=torque,
                    velocity=velocity,
                    reference=desired.copy(),
                )
            else:
                view(g.edges().find("driving/is_constrained"))[:] = 1
                view(g.edges().find("aim_angle")).reshape(-1)[:] = desired

        scene.animator().insert(obj, animate)
        hands.append(
            (
                side,
                slots,
                joint_slot,
                target,
                lower,
                upper,
                control,
                effort,
                velocity_limit,
                meta["root_body"],
            )
        )
    if args.paper:
        from fold_env.uipc_paper import add_supported_paper

        hand_floor_audit={}
        paper_slot, paper_rest, paper_faces, support_height = add_supported_paper(
            scene, all_hand_contacts, mesh_path=ROOT / args.paper_mesh if args.paper_mesh else None,
            grasp_assist=args.grasp_assist, virtual_thumb_contacts=virtual_thumb_contacts,
            assist_stiffness=args.paper_assist_stiffness, dt=args.dt,
            score_pattern=ROOT / args.paper_score_pattern if args.paper_score_pattern else None,
            hand_paper_friction=args.hand_paper_friction,hand_floor=args.hand_floor,
            hand_floor_audit=hand_floor_audit,hand_paper_resistance=args.hand_paper_resistance
        )
        if args.hand_floor:
            (out/'hand_floor_native_contacts.json').write_text(json.dumps(hand_floor_audit,indent=2)+'\n')
        rest_tri = paper_rest[paper_faces][:, :, [0, 2]]
        inv_dm = np.linalg.inv(
            np.stack(
                (rest_tri[:, 1] - rest_tri[:, 0], rest_tri[:, 2] - rest_tri[:, 0]),
                axis=2,
            )
        )
        paper_states = [paper_rest.copy()]
    initial_dir = out / "initial"
    initial_dir.mkdir(exist_ok=True)
    np.savez_compressed(
        initial_dir / "trajectory.npz",
        **{
            side: np.array([[view(slot.geometry().transforms())[0] for slot in slots]])
            for side, slots, *_ in hands
        },
    )
    if args.paper:
        np.savez_compressed(
            initial_dir / "paper_trajectory.npz",
            positions=[paper_rest],
            triangles=paper_faces,
        )
    (out / "run_config.json").write_text(
        json.dumps(
            {"args": vars(args), "contact_exclusions": contact_exclusions}, indent=2
        )
        + "\n"
    )
    world.init(scene)
    if not world.is_valid():
        raise RuntimeError("Invalid full hand scene")
    if contacts_enabled:
        from uipc.core import ContactSystemFeature
        from uipc.geometry import Geometry

        contact_feature = world.features().find(ContactSystemFeature)
        if contact_feature is None:
            raise RuntimeError("Native contact reporting unavailable")
        hand_vertex_ranges = {}
        for side, slots, *_ in hands:
            hand_vertex_ranges[side] = []
            for slot in slots:
                geo = slot.geometry()
                offset = int(
                    np.asarray(
                        view(geo.meta().find(builtin.global_vertex_offset))
                    ).reshape(-1)[0]
                )
                hand_vertex_ranges[side].append(
                    (offset, offset + geo.vertices().size())
                )
        contact_geometries = {
            name: Geometry() for name in ("PT+N", "EE+N", "PE+N", "PP+N")
        }
        paper_offset = int(
            np.asarray(
                view(paper_slot.geometry().meta().find(builtin.global_vertex_offset))
            ).reshape(-1)[0]
        )
    start = time.monotonic()
    samples = []
    trajectories = {side: [] for side, *_ in hands}
    if resume is not None:
        if not world.recover(start_frame) or world.frame() != start_frame:
            raise RuntimeError("Native checkpoint recovery failed")
        world.retrieve()
        for side, slots, _, _, _, _, control, *_ in hands:
            recovered = np.array(
                [view(slot.geometry().transforms())[0] for slot in slots]
            )
            if not np.allclose(
                recovered, resume["trajectories"][side][-1], rtol=0, atol=1e-10
            ):
                raise RuntimeError("Recovered hand transforms differ from checkpoint")
            control.update(
                {k: np.asarray(v) for k, v in resume["controls"][side].items()}
            )
        samples = resume["samples"]
        trajectories = resume["trajectories"]
        if args.paper:
            recovered = np.asarray(view(paper_slot.geometry().positions())).reshape(
                -1, 3
            )
            if not np.allclose(
                recovered, resume["paper_states"][-1], rtol=0, atol=1e-10
            ):
                raise RuntimeError("Recovered paper differs from checkpoint")
            paper_states = resume["paper_states"]
        print(
            json.dumps({"recovered_frame": start_frame, "source": args.resume_from}),
            flush=True,
        )
    else:
        start_frame = 0
    if environment_factory is not None:
        return environment_factory(locals())

    if args.interaction_recovery_smoke:
        from fold_env.interactive import recovery_smoke

        recovery_smoke(locals())
        sys.exit(0)

    if args.interaction_smoke:
        from fold_env.interactive import smoke

        smoke(locals())
        sys.exit(0)

    if args.solver_timers:
        Timer.enable_all()
        Timer.report_as_json()
    for frame in range(start_frame, args.stop_after or args.steps):
        frame_start = time.monotonic()
        world.advance()
        world.retrieve()
        stats = engine.frame_stats()
        if args.solver_timers:
            with (out / "solver_timers.jsonl").open("a") as stream:
                stream.write(json.dumps({"frame": frame + 1, "timers": Timer.report_as_json()}) + "\n")
        row = {"frame": frame + 1, "solver": stats, "hands": {}}
        for (
            side,
            slots,
            joint_slot,
            target,
            lower,
            upper,
            control,
            effort,
            velocity_limit,
            root,
        ) in hands:
            transforms = np.array([view(s.geometry().transforms())[0] for s in slots])
            angles = np.array(
                view(joint_slot.geometry().edges().find("angle"))
            ).reshape(-1)
            if args.native_servo:
                update_native_servo_torque(control, angles)
            if not np.isfinite(transforms).all() or not np.isfinite(angles).all():
                raise RuntimeError("Nonfinite articulation")
            previous_angles = (
                np.asarray(samples[-1]["hands"][side]["angles"])
                if samples
                else np.zeros_like(angles)
            )
            measured_velocity = (angles - previous_angles) / args.dt
            if args.torque_control:
                current_reference = control["reference"]
            elif side in grasp_motions:
                _, current_reference = grasp_motions[side].sample(
                    (frame + 1) / args.steps
                )
            else:
                current_reference = target * min((frame + 1) / (args.steps * 0.75), 1.0)
            row["hands"][side] = {
                "angles": angles.tolist(),
                "max_torque_fraction": float((abs(control["torque"]) / effort).max()),
                "max_velocity_fraction": float(
                    (abs(measured_velocity) / velocity_limit).max()
                ),
                "wrist_x_m": float(transforms[root, 0, 3]),
                "max_target_error_rad": float(abs(angles - target).max()),
                "max_current_reference_error_rad": float(
                    abs(angles - current_reference).max()
                ),
                "max_limit_violation_rad": float(
                    np.maximum(lower - angles, angles - upper).clip(0).max()
                ),
                "max_affine_strain": float(
                    abs(
                        np.linalg.svd(transforms[:, :3, :3], compute_uv=False) - 1
                    ).max()
                ),
            }
            trajectories[side].append(transforms)
        if args.paper:
            paper_q = np.array(view(paper_slot.geometry().positions())).reshape(-1, 3)
            tri = paper_q[paper_faces]
            ds = np.stack((tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=2)
            strain = float(abs(np.linalg.svd(ds @ inv_dm, compute_uv=False) - 1).max())
            clearance = float(paper_q[:, 1].min() - support_height - 5e-5)
            if contacts_enabled:
                count, energy = 0, 0.0
                per_hand = {side: 0 for side in hand_vertex_ranges}
                per_body = {
                    side: dict.fromkeys(names, 0)
                    for side, names in hand_body_names.items()
                }
                for primitive, geo in contact_geometries.items():
                    contact_feature.contact_energy(primitive, geo)
                    topo = (
                        np.asarray(view(geo.instances().find("topo"))).reshape(
                            geo.instances().size(), -1
                        )
                        if geo.instances().size()
                        else np.empty((0, 4), int)
                    )
                    energies = np.asarray(view(geo.instances().find("energy"))).reshape(
                        -1
                    )
                    on_paper = (topo >= paper_offset) & (
                        topo < paper_offset + len(paper_rest)
                    )
                    mask = on_paper.any(axis=1) & (~on_paper).any(axis=1)
                    count += int((mask & (energies > 0)).sum())
                    energy += float(energies[mask].sum())
                    for side, ranges in hand_vertex_ranges.items():
                        on_hand = np.zeros(topo.shape, bool)
                        for name, (low, high) in zip(hand_body_names[side], ranges):
                            on_body = (topo >= low) & (topo < high)
                            on_hand |= on_body
                            per_body[side][name] += int(
                                (mask & on_body.any(axis=1) & (energies > 0)).sum()
                            )
                        per_hand[side] += int(
                            (mask & on_hand.any(axis=1) & (energies > 0)).sum()
                        )
                row["hand_paper_contact"] = {
                    "active_primitives": count,
                    "native_energy": energy,
                    "per_hand_active": per_hand,
                    "per_body_active": per_body,
                }
            row["paper"] = {
                "max_principal_strain": strain,
                "support_clearance_m": clearance,
                "max_speed_ms": float(
                    np.linalg.norm((paper_q - paper_states[-1]) / args.dt, axis=1).max()
                ),
            }
            if args.closure_plan:
                row["paper"]["edge_lift_m"] = {
                    side: float(np.median((paper_q - paper_rest)[mask, 1]))
                    for side, mask in {
                        "left": paper_rest[:, 0] < -0.18,
                        "right": paper_rest[:, 0] > 0.18,
                    }.items()
                }
            if not np.isfinite(paper_q).all() or strain > 0.02 or clearance < -1e-6:
                np.savez_compressed(
                    out / "paper_failure.npz", positions=paper_q, triangles=paper_faces
                )
                raise RuntimeError(f"Paper validation failed: {row['paper']}")
            paper_states.append(paper_q.copy())
        samples.append(row)
        row["wall_seconds"] = time.monotonic() - frame_start
        if (
            not stats.get("converged")
            or not stats.get("completed")
            or stats.get("hit_newton_limit")
        ):
            (out / "failed_frame.json").write_text(json.dumps(row, indent=2))
            np.savez_compressed(out / "failed_hand_trajectory.npz", **trajectories)
            if args.paper:
                np.savez_compressed(
                    out / "failed_paper_trajectory.npz",
                    positions=paper_states,
                    triangles=paper_faces,
                )
            raise RuntimeError("Joint solver failed")
        if (frame + 1) % 10 == 0:
            if args.dump_state and not world.dump():
                raise RuntimeError("Native checkpoint dump failed")
            np.savez_compressed(out / "checkpoint_trajectory.npz", **trajectories)
            if args.paper:
                np.savez_compressed(
                    out / "checkpoint_paper_trajectory.npz",
                    positions=paper_states,
                    triangles=paper_faces,
                )
            (out / "checkpoint.json").write_text(
                json.dumps(
                    {
                        "args": vars(args),
                        "samples": samples,
                        "controls": {
                            side: {k: v.tolist() for k, v in control.items()}
                            for side, _, _, _, _, _, control, *_ in hands
                        },
                    },
                    indent=2,
                )
            )
        if frame % 10 == 0 or frame == args.steps - 1:
            print(json.dumps(row), flush=True)
    passed = all(
        v["max_target_error_rad"] < 0.02
        and v["max_limit_violation_rad"] < 0.01
        and v["max_affine_strain"] < 0.01
        for v in samples[-1]["hands"].values()
    )
    passed = passed and all(
        v["max_limit_violation_rad"] < 0.01
        and v["max_affine_strain"] < 0.01
        and v["max_torque_fraction"] <= 1.000001
        and v["max_velocity_fraction"] <= 1.05
        for row in samples
        for v in row["hands"].values()
    )
    if args.floating_wrist and not args.grasp_plan:
        passed = passed and all(
            abs(
                v["wrist_x_m"]
                - base_transforms[side][0][3]
                - (0.0 if args.press else 0.01)
            )
            < 1e-4
            for side, v in samples[-1]["hands"].items()
        )
    if args.press:
        passed = (
            passed
            and sum(s["hand_paper_contact"]["active_primitives"] > 0 for s in samples)
            >= 5
        )
    if args.grasp_plan:
        for side, _, _, _, _, _, _, _, _, root in hands:
            expected, _ = grasp_motions[side].sample(1.0)
            passed = (
                passed
                and float(abs(trajectories[side][-1][root] - expected).max()) < 0.001
            )
    report = {
        "scope": __doc__,
        "args": vars(args),
        "config": cfg,
        "base_transforms": base_transforms,
        "contact_exclusions": contact_exclusions,
        "samples": samples,
        "wall_seconds": time.monotonic() - start,
        "passed": passed,
        "ppo_ready": False,
        "completed_motion": len(samples) == args.steps,
    }
    if args.closure_plan and not args.fold_test:
        held = samples[int(0.9 * len(samples)) :]
        # Both paper edges must stay lifted under gravity, with contact on each hand.
        # This is a loaded hold screen, not proof of an entire fold or zero slip.
        report["lift_hold_passed"] = bool(held) and all(
            all(
                h > args.lift_height * 0.5 for h in row["paper"]["edge_lift_m"].values()
            )
            and all(
                n > 0 for n in row["hand_paper_contact"]["per_hand_active"].values()
            )
            for row in held
        )
        report["two_finger_hold_passed"] = bool(held) and all(
            all(
                row["hand_paper_contact"]["per_body_active"][side][
                    f"{side}_{finger}_DP"
                ]
                > 0
                for side in ("left", "right")
                for finger in ("thumb", "index")
            )
            for row in held
        )
        passed = (
            passed and report["lift_hold_passed"] and report["two_finger_hold_passed"]
        )
        report["passed"] = passed
    if args.fold_test:
        # Material-coordinate pairing and panel normals, independent of hand targets.
        lookup = {tuple(np.round(p, 12)): i for i, p in enumerate(paper_rest)}
        right_ids = np.flatnonzero(paper_rest[:, 0] > 0.01)
        left_ids = np.array(
            [
                lookup[
                    tuple(
                        np.round(
                            [-paper_rest[i, 0], paper_rest[i, 1], paper_rest[i, 2]], 12
                        )
                    )
                ]
                for i in right_ids
            ]
        )
        centers = paper_rest[paper_faces].mean(axis=1)[:, 0]
        angles, gaps = [], []
        for q in paper_states[-10:]:
            tri = q[paper_faces]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            left = normals[centers < -0.01].sum(axis=0)
            right = normals[centers > 0.01].sum(axis=0)
            cosine = np.dot(left, right) / max(
                np.linalg.norm(left) * np.linalg.norm(right), 1e-30
            )
            angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
            gaps.append(float(np.linalg.norm(q[right_ids] - q[left_ids], axis=1).max()))
        checks = {
            "released": all(
                x["hand_paper_contact"]["active_primitives"] == 0 for x in samples[-10:]
            ),
            "angle_above_170deg": min(angles) > 170,
            "alignment_within_5mm": max(gaps) < 0.005,
            "settled_below_1cm_s": max(
                x["paper"]["max_speed_ms"] for x in samples[-10:]
            )
            < 0.01,
        }
        report["fold_checks"] = checks
        report["recent_fold_angle_deg"] = angles
        report["recent_max_pair_gap_m"] = gaps
        passed = passed and all(checks.values())
        report["passed"] = passed
    if not report["completed_motion"]:
        passed = False
        report["passed"] = False
        report["scope"] = (
            "Diagnostic motion prefix only; not a completed approach or grasp."
        )
    (out / "result.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(out / "trajectory.npz", **trajectories)
    if args.paper:
        np.savez_compressed(
            out / "paper_trajectory.npz", positions=paper_states, triangles=paper_faces
        )
    if not passed and report["completed_motion"]:
        raise RuntimeError("Articulated hand motion screen failed")


if __name__ == "__main__":
    main()
