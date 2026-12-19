"""Joint-space inertia and implicit PD prediction for the official rigid hand."""

import numpy as np

NATIVE_SERVO_VERSION = 'implicit_pd_total_budget_v4'


def _cross3(a, b):
    """Fixed-size cross product, avoiding NumPy's repeated axis setup.

    The hand dynamics below only uses length-three vectors. Keep the same
    component operations and dtype; no approximation to the dynamics.
    """
    return np.array((a[1]*b[2]-a[2]*b[1],
                     a[2]*b[0]-a[0]*b[2],
                     a[0]*b[1]-a[1]*b[0]))


def joint_mass_matrix(
    meta,
    data,
    transforms,
    gravity=None,
    base_acceleration=None,
    base_omega=None,
    base_alpha=None,
    joint_velocity=None,
):
    """Rigid-body kinetic-energy matrix, with wrist held fixed in this solve."""
    joints = meta["joints"]
    n = len(joints)
    origins, axes = [], []
    incoming = {j["child"]: i for i, j in enumerate(joints)}
    for j in joints:
        parent = j["parent"]
        delta = transforms[parent] @ np.linalg.inv(data[f"body{parent}_transform"])
        origins.append((delta @ np.r_[j["origin_world"], 1])[:3])
        axes.append(delta[:3, :3] @ np.asarray(j["axis_world"]))
    mass_matrix = np.zeros((n, n))
    gravity_torque = np.zeros(n)
    acceleration = (
        np.zeros(3) if base_acceleration is None else np.asarray(base_acceleration)
    )
    omega = np.zeros(3) if base_omega is None else np.asarray(base_omega)
    alpha = np.zeros(3) if base_alpha is None else np.asarray(base_alpha)
    qdot = np.zeros(n) if joint_velocity is None else np.asarray(joint_velocity)
    root_position = transforms[meta["root_body"], :3, 3]
    for body, _ in enumerate(meta["bodies"]):
        tf = transforms[body]
        center = (tf @ np.r_[data[f"body{body}_center"], 1])[:3]
        inertia = tf[:3, :3] @ data[f"body{body}_inertia"] @ tf[:3, :3].T
        linear, angular = np.zeros((3, n)), np.zeros((3, n))
        current = body
        while current in incoming:
            index = incoming[current]
            angular[:, index] = axes[index]
            linear[:, index] = _cross3(axes[index], center - origins[index])
            current = joints[index]["parent"]
        if gravity is not None:
            gravity_torque -= (
                float(data[f"body{body}_mass"]) * linear.T @ np.asarray(gravity)
            )
            r = center - root_position
            relative_velocity, relative_omega = linear @ qdot, angular @ qdot
            body_acceleration = (
                acceleration
                + _cross3(alpha, r)
                + _cross3(omega, _cross3(omega, r))
                + 2 * _cross3(omega, relative_velocity)
            )
            rotational_bias = (
                inertia @ (alpha + _cross3(omega, relative_omega))
                + _cross3(omega + relative_omega, inertia @ (omega + relative_omega))
                - _cross3(relative_omega, inertia @ relative_omega)
            )
            gravity_torque += (
                float(data[f"body{body}_mass"]) * linear.T @ body_acceleration
                + angular.T @ rotational_bias
            )
        mass_matrix += (
            float(data[f"body{body}_mass"]) * linear.T @ linear
            + angular.T @ inertia @ angular
        )
    return mass_matrix if gravity is None else (mass_matrix, gravity_torque)


def stable_pd(q, velocity, desired, mass_matrix, kp, kd, dt, effort, feedforward=None):
    """Predict next-step response before applying effort-saturated torques.

    This is a controller approximation, not the simulator's implicit joint solve.
    Actual torque, speed, and tracking still need runtime checks.
    """
    rhs = kp * (desired - q - dt * velocity) - kd * velocity
    acceleration = np.linalg.solve(
        mass_matrix + np.eye(len(q)) * (kd * dt + kp * dt**2), rhs
    )
    torque = rhs - (kd * dt + kp * dt**2) * acceleration
    if feedforward is not None:
        torque += feedforward
    return np.clip(torque, -effort, effort)


def bounded_native_servo(q, desired, lower, upper, velocity_limit, effort,
                         kp, kd, dt, feedforward=None, *, effort_only=False,
                         tracking_velocity_limit=None):
    """Finite implicit spring/damper parameters, with an analytic effort bound.

    The native angle penalty is solved together with contacts. Its energy uses
    timestep-scaled units: caller uploads K * dt**2 / (parent_mass+child_mass).
    Within official joint/velocity limits plus existing numerical margins,
    total motor torque uses at most 95% of effort. The spring receives the
    remaining budget after actual feedforward and worst-case damping torque.
    Persistent contact error therefore produces restoring torque without the
    free-space inertia softening or an artificial tiny position-error cap.
    This is not a position constraint. Actual velocity is checked after solving.
    """
    if dt <= 0 or kp <= 0 or kd <= 0:
        raise ValueError('Native servo requires positive dt/kp/kd')
    if tracking_velocity_limit is not None and (
            effort_only or not np.isfinite(tracking_velocity_limit) or tracking_velocity_limit<=0):
        raise ValueError('Tracking speed limit requires a positive finite value and bounded-rate servo')
    q, desired = np.asarray(q), np.asarray(desired)
    external = np.zeros_like(q) if feedforward is None else np.asarray(feedforward)
    external = np.clip(external, -.2*effort, .2*effort)
    reference = np.clip(desired, lower, upper)
    # A valid next state is within one official-speed step of the measured q.
    # Budget against that reachable interval, rather than every angle the
    # joint could ever reach; the latter needlessly weakens a closed grasp.
    worst_error = abs(reference-q) + 1.05*velocity_limit*dt
    damping = np.minimum(kd, .4*effort/(1.05*velocity_limit))
    # Also bound unloaded steady correction speed; actual loaded motion still
    # passes the original post-solve velocity check.
    remaining = .95*effort-abs(external)-damping*(1.05*velocity_limit)
    effort_bound = remaining/np.maximum(worst_error, 1e-12)
    # Correction-speed bound uses present error. Including an extra possible
    # next-step displacement here would double-count damping and unnecessarily
    # soften a loaded joint. The full interval remains in effort_bound above.
    proportional = np.minimum(kp, effort_bound)
    if not effort_only:
        # A slowly commanded joint can accumulate tracking error while blocked
        # by paper. Bound its subsequent motor catch-up speed separately from
        # the official hardware speed used in the effort/safety budget above.
        correction_speed=(velocity_limit if tracking_velocity_limit is None else
                          np.minimum(velocity_limit,tracking_velocity_limit))
        rate_bound = .85*damping*correction_speed/np.maximum(abs(reference-q), 1e-12)
        proportional = np.minimum(proportional, rate_bound)
    # The optional effort-only allocation removes the unloaded terminal-speed
    # estimate, not the analytic torque budget or actual post-solve speed check.
    # Under contact that estimate can unnecessarily weaken a stationary grasp.
    stiffness = proportional + damping/dt
    aim = (proportional*reference + damping/dt*q)/stiffness
    return aim, stiffness, external


def update_native_servo_torque(control, angles):
    """Report actual post-solve motor torque, not a pre-solve prediction."""
    control['torque'] = (control['drive_stiffness']*(control['drive_aim']-angles)
                        + control['drive_feedforward'])
