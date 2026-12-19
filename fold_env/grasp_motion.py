"""Collision-checkable wrist/joint waypoints for approaching a paper edge."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class GraspApproach:
    def __init__(self, side, initial_wrist, target_wrist, target_joints):
        sign = 1 if side == "left" else -1
        far = initial_wrist.copy()
        far[:3, 3] = [-sign * 0.50, 0.20, 0.0]
        high = target_wrist.copy()
        high[0, 3] -= sign * 0.15
        high[1, 3] += 0.20
        low = target_wrist.copy()
        low[0, 3] -= sign * 0.15
        self.times = np.array([0.0, 0.2, 0.5, 0.7, 0.9, 1.0])
        self.wrists = np.array(
            [initial_wrist, far, high, low, target_wrist, target_wrist]
        )
        zero = np.zeros_like(target_joints)
        self.joints = np.array(
            [zero, zero, target_joints, target_joints, target_joints, target_joints]
        )
        self.rotations = [
            Slerp([0.0, 1.0], Rotation.from_matrix(self.wrists[i : i + 2, :3, :3]))
            for i in range(5)
        ]

    def sample(self, fraction):
        fraction = np.clip(fraction, 0.0, 1.0)
        i = min(int(np.searchsorted(self.times, fraction, side="right")) - 1, 4)
        t = (fraction - self.times[i]) / (self.times[i + 1] - self.times[i])
        weight = 0.5 - 0.5 * np.cos(np.pi * t)
        wrist = np.eye(4)
        wrist[:3, :3] = self.rotations[i](weight).as_matrix()
        wrist[:3, 3] = (1 - weight) * self.wrists[i, :3, 3] + weight * self.wrists[
            i + 1, :3, 3
        ]
        joints = (1 - weight) * self.joints[i] + weight * self.joints[i + 1]
        return wrist, joints

    def base_inertia(self, fraction, duration, dt):
        """Backward target-pose differences matching the first-order integrator."""
        now, _ = self.sample(fraction)
        prev, _ = self.sample(fraction - dt / duration)
        prev2, _ = self.sample(fraction - 2 * dt / duration)
        acceleration = (now[:3, 3] - 2 * prev[:3, 3] + prev2[:3, 3]) / dt**2
        omega = Rotation.from_matrix(now[:3, :3] @ prev[:3, :3].T).as_rotvec() / dt
        old_omega = (
            Rotation.from_matrix(prev[:3, :3] @ prev2[:3, :3].T).as_rotvec() / dt
        )
        return acceleration, omega, (omega - old_omega) / dt


class GraspLift(GraspApproach):
    """Approach, close using actuator targets, lift 2 cm, then hold."""

    def __init__(
        self,
        side,
        initial_wrist,
        target_wrist,
        target_joints,
        closed_joints,
        lift_height=0.02,
    ):
        super().__init__(side, initial_wrist, target_wrist, target_joints)
        self.closed_joints = np.asarray(closed_joints)
        self.lift_height = lift_height

    def sample(self, fraction):
        fraction = float(np.clip(fraction, 0, 1))
        if fraction <= 0.6:
            return super().sample(fraction / 0.6)
        wrist, joints = super().sample(1.0)
        close = np.clip((fraction - 0.6) / 0.15, 0, 1)
        weight = 0.5 - 0.5 * np.cos(np.pi * close)
        joints = (1 - weight) * joints + weight * self.closed_joints
        lift = np.clip((fraction - 0.75) / 0.15, 0, 1)
        wrist[1, 3] += self.lift_height * (0.5 - 0.5 * np.cos(np.pi * lift))
        return wrist, joints


class GraspFold(GraspLift):
    """16-second actuator-only fold trial; first 5 seconds exactly match GraspLift.

    Right hand turns the held edge, left hand releases and clears before closure,
    then presses across the center crease. Both hands withdraw before settling.
    This prescribes hand targets only; successful paper folding is not assumed.
    """

    def __init__(self, side, *args, time_scale=1.0, release_first=False, press_plan=None, **kwargs):
        super().__init__(side, *args, **kwargs)
        self.side = side
        self.time_scale = time_scale
        self.release_first = release_first
        self.press_plan = press_plan
        self.duration = 5.0 + 11.0 * time_scale
        self.flat_rotation = Slerp(
            [0, 1],
            Rotation.from_matrix([self.wrists[-1, :3, :3], self.wrists[0, :3, :3]]),
        )

    @staticmethod
    def ease(t, start, end):
        return 0.5 - 0.5 * np.cos(np.pi * np.clip((t - start) / (end - start), 0, 1))

    def sample(self, fraction):
        t = float(np.clip(fraction, 0, 1)) * self.duration
        if t <= 5.0:
            return super().sample(t / 5.0)
        t = 5.0 + (t - 5.0) / self.time_scale
        wrist, joints = super().sample(1.0)
        opened = self.joints[-1]
        if self.side == "right":
            turn_start = 5.5 if self.release_first else 5.0
            theta = np.pi * self.ease(t, turn_start, turn_start + 3)
            rotation = Rotation.from_rotvec([0, 0, theta]).as_matrix()
            pivot = np.array([0, self.lift_height, 0])
            wrist[:3, 3] = pivot + rotation @ (wrist[:3, 3] - pivot)
            wrist[:3, :3] = rotation @ wrist[:3, :3]
            wrist[1, 3] -= (self.lift_height - 0.0005) * self.ease(
                t, turn_start + 3, turn_start + 4
            )
            release_start = 12.5 if self.press_plan is None else self.press_plan.get('release_start',12.5)
            weight = self.ease(t, release_start, release_start+.5)
            joints = (1 - weight) * joints + weight * opened
            wrist[0, 3] -= 0.2 * self.ease(t, release_start+.5, release_start+1.)
            wrist[1, 3] += 0.15 * self.ease(t, release_start+1., release_start+1.5)
        else:
            release_start = 5.0 if self.release_first else 6.0
            if self.press_plan is not None:
                release_start = self.press_plan.get('left_release_start',release_start)
            weight = self.ease(t, release_start, release_start + 0.5)
            joints = (1 - weight) * joints + weight * opened
            clear_x = -.5 if self.press_plan is None else self.press_plan.get('left_clear_x',-.5)
            wrist[0, 3] += (clear_x - wrist[0, 3]) * self.ease(
                t, release_start + 0.5, release_start + 1.5
            )
            flat_start = 7.5 if self.press_plan is None else self.press_plan.get('left_flat_start',7.5)
            wrist[1, 3] += (0.20 - wrist[1, 3]) * self.ease(t,7.5,8.5)
            weight = self.ease(t, flat_start, flat_start+1.)
            wrist[:3, :3] = self.flat_rotation(weight).as_matrix()
            joints = joints * (1 - weight)
            if self.press_plan is not None:
                joints += weight * np.asarray(self.press_plan["joint_positions"])
            # A delayed turn first clears the original pinch from the sheet;
            # the subsequent press phases keep their existing relative timing.
            t -= flat_start-7.5
            weight = self.ease(t, 8.5, 9.5)
            overhead = np.array([-0.12, 0.15, -0.12])
            depth, sweep = 0.139, 0.24
            if self.press_plan is not None:
                overhead = np.asarray(self.press_plan["wrist_start_xyz"]).copy()
                depth = self.press_plan["approach_height_m"]
                overhead[1] += depth
                sweep = self.press_plan["sweep_m"]
            wrist[:3, 3] += (overhead - wrist[:3, 3]) * weight
            wrist[1, 3] -= depth * self.ease(t, 9.5, 10.5)
            if self.press_plan is not None and self.press_plan.get('mode')=='taps':
                wrist[1,3]+=depth*(self.ease(t,10.7,10.95)-self.ease(t,11.2,11.45)
                                     +self.ease(t,11.65,11.9)-self.ease(t,12.15,12.4)
                                     +self.ease(t,12.6,12.9))
                wrist[2,3]+=.5*sweep*(self.ease(t,10.95,11.2)+self.ease(t,11.9,12.15))
            else:
                wrist[2, 3] += sweep * self.ease(t, 10.5, 12)
                wrist[1, 3] += depth * self.ease(t, 12, 12.5)
        return wrist, joints
