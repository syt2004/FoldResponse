"""Bound finger-command lead during a learned release against native contact.

This is a declared execution guard, not a learned action. It only limits an
opening joint when its command outruns the measured joint. Wrist withdrawal,
other joints, physical states, attachments and collision settings stay intact.
"""
import numpy as np


RELEASE_TRACKING_V1 = dict(version='released_finger_tracking_v1',
    maximum_lead_degrees=3., minimum_opening_rad_s=.02)
RELEASE_TRACKING_V2 = dict(version='observed_release_finger_tracking_v2',
    maximum_lead_degrees=3., minimum_opening_rad_s=.02)
RELEASE_TRACKING_CONFIGS = (RELEASE_TRACKING_V1, RELEASE_TRACKING_V2)


class ReleasedFingerTracking:
    def __init__(self, scale, dt, joint_speed_limit, config):
        self.scale = np.asarray(scale, dtype=float)
        if (config not in RELEASE_TRACKING_CONFIGS or self.scale.shape != (56,) or
                not np.isfinite(self.scale).all() or np.any(self.scale <= 0) or
                not np.isfinite(dt) or dt <= 0 or
                not np.isfinite(joint_speed_limit) or joint_speed_limit <= 0):
            raise ValueError('Invalid released-finger tracking contract')
        self.dt, self.joint_speed_limit = float(dt), float(joint_speed_limit)
        self.config = dict(config)
        self.active = set()
        self.events = []
        self.corrected_steps = 0
        self.operation = None
        self.observed_captures = set()

    def apply(self, action, raw, captures, contacts, opening_hands, fold_stable,
              operation, step):
        result = np.asarray(action, dtype=float).copy()
        if result.shape != (56,) or not np.isfinite(result).all():
            raise ValueError('Expected finite bimanual velocity commands')
        if operation != self.operation:
            self.operation = operation
            self.observed_captures.clear()
        self.observed_captures.update(s for s in ('left', 'right') if captures[s] > 0)
        active = set()
        lead = np.deg2rad(self.config['maximum_lead_degrees'])
        for h, side in enumerate(('left', 'right')):
            # Actual releases need protection even if a short policy chunk
            # opens before the longer release forecast is committed, or the
            # paper settles outside that forecast's stricter entry tolerance.
            # The per-joint opening-drive test below still preserves closing.
            release_evidence = (side in self.observed_captures if self.config == RELEASE_TRACKING_V2
                                else fold_stable and opening_hands[h])
            if not (release_evidence and
                    captures[side] == 0 and contacts[side] > 0):
                continue
            channels = slice(h*28+6, (h+1)*28)
            commanded = np.asarray(raw['targets'])[h*38+16:h*38+38]
            actual = np.asarray(raw['joint_positions'])[h]
            velocity = result[channels] * self.scale[channels]
            opening = (commanded*velocity < 0) & (
                np.abs(velocity) > self.config['minimum_opening_rad_s'])
            direction = np.sign(commanded)
            next_command = commanded + self.dt*velocity
            excess = direction*(actual-next_command) > lead
            selected = opening & excess
            if not selected.any():
                continue
            # Reduce drive into a blocked joint. If an existing command is
            # already ahead, relieve it at the same bounded actuator rate;
            # never reset an actual angle or jump the command to the sensor.
            boundary = actual - direction*lead
            corrected = np.clip((boundary-commanded)/self.dt,
                                -self.joint_speed_limit, self.joint_speed_limit)
            corrected = np.clip(corrected/self.scale[channels], -1., 1.)
            block = result[channels]
            block[selected] = corrected[selected]
            active.add(side)
            if side not in self.active:
                self.events.append(dict(step=step, operation=operation, side=side,
                    event='release_tracking_begin', joints=np.flatnonzero(selected).tolist(),
                    maximum_lead_degrees=float(np.rad2deg(np.max(
                        direction[selected]*(actual[selected]-commanded[selected]))))))
        for side in self.active-active:
            self.events.append(dict(step=step, operation=operation, side=side,
                                    event='release_tracking_end'))
        self.active = active
        self.corrected_steps += bool(active)
        return result
