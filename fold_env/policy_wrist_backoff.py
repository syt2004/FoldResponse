"""Slow commanded wrist motion when the previous valid solve became difficult.

This changes robot command rates only. It neither accepts a failed solve nor
changes contact, paper, solver tolerances, or predicted finger commands.
"""
import math
import numpy as np


WRIST_SOLVER_BACKOFF_V1 = dict(version='previous_valid_solve_v1',
    target_iterations=8, minimum_scale=.125, recovery_per_second=.2)
WRIST_SOLVER_BACKOFF_V2 = dict(WRIST_SOLVER_BACKOFF_V1,
    version='captured_hinge_previous_valid_solve_v2',scope='captured_hinge')
WRIST_SOLVER_BACKOFF_CONFIGS=(WRIST_SOLVER_BACKOFF_V1,WRIST_SOLVER_BACKOFF_V2)


class WristSolverBackoff:
    def __init__(self, dt, config):
        if config not in WRIST_SOLVER_BACKOFF_CONFIGS or not np.isfinite(dt) or dt <= 0:
            raise ValueError('Unsupported wrist solver backoff contract')
        self.dt=float(dt)
        self.config=dict(config)
        self.scale=1.
        self.applied_scale=1.
        self.operation=None
        self.corrected_steps=0
        self.events=[]

    def apply(self, action, operation, step, captured_hinge=None):
        if operation != self.operation:
            # Goal boundaries already require released hands. Reset here so a
            # native released-boundary suffix has the same controller state.
            if self.operation is not None and self.scale < 1.:
                self.events.append(dict(step=step,operation=operation,event='boundary_reset'))
            self.operation=operation
            self.scale=1.
        result=np.asarray(action,dtype=float).copy()
        if result.shape != (56,) or not np.isfinite(result).all():
            raise ValueError('Expected finite dual-hand velocity commands')
        eligible=np.ones(2,bool)
        if self.config==WRIST_SOLVER_BACKOFF_V2:
            eligible=np.asarray([False,False] if captured_hinge is None else captured_hinge,bool)
            if eligible.shape!=(2,):raise ValueError('Expected two actual captured-hinge hand flags')
        if not eligible.any():
            # Preserve approach/closure coordination and free withdrawal.
            # Wrist-only slowing is reserved for an already acquired hinge
            # fold; it must not make a closing hand miss its paper position.
            self.applied_scale=1.
            return result
        self.applied_scale=self.scale
        if self.scale < 1.:
            for hand in np.flatnonzero(eligible):
                result[hand*28:hand*28+6]*=self.scale
            self.corrected_steps+=1
        return result

    def observe_valid_solve(self, iterations, step):
        if isinstance(iterations,bool) or int(iterations)!=iterations or iterations < 0:
            raise ValueError('Invalid Newton iteration count')
        target=max(self.config['minimum_scale'],min(1.,math.sqrt(
            self.config['target_iterations']/max(1,int(iterations)))))
        before=self.scale
        self.scale=min(target,before+self.config['recovery_per_second']*self.dt)
        if self.scale < before or (self.scale==1. and before<1.):
            self.events.append(dict(step=step,operation=self.operation,
                event='wrist_backoff' if self.scale<before else 'wrist_rate_recovered',
                iterations=int(iterations),previous_scale=before,next_scale=self.scale))
