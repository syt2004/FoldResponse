"""Passive damping schedule with an optional contact-aware release transition."""
import math

CAPTURE_DRAG_TRANSITION_V1=dict(version='observed_capture_log_drag_v1',seconds=.5)
CAPTURE_DRAG_TRANSITION_V2=dict(version='solver_guarded_capture_log_drag_v2',seconds=.5,
                              maximum_newton_iterations=32)
CAPTURE_DRAG_TRANSITIONS=(CAPTURE_DRAG_TRANSITION_V1,CAPTURE_DRAG_TRANSITION_V2)


class CaptureDragTransition:
    """Fade the previous passive drag after a real first capture; never add force targets."""
    def __init__(self,config,dt,initial_rate):
        if (config not in CAPTURE_DRAG_TRANSITIONS or not math.isfinite(dt) or dt<=0
                or not math.isfinite(initial_rate) or initial_rate<0):
            raise ValueError('Invalid capture-drag transition')
        self.config=dict(config);self.dt=float(dt);self.initial_rate=float(initial_rate)
        self.restore(None)

    def snapshot(self):
        state=dict(elapsed=self.elapsed,start_rate=self.start_rate,previous_rate=self.previous_rate)
        if self.config==CAPTURE_DRAG_TRANSITION_V2:
            state.update(last_valid_iterations=self.last_valid_iterations,held_steps=self.held_steps)
        return state

    def restore(self,state):
        state=state or dict(elapsed=None,start_rate=self.initial_rate,previous_rate=self.initial_rate)
        self.elapsed=state['elapsed'];self.start_rate=float(state['start_rate']);self.previous_rate=float(state['previous_rate'])
        self.last_valid_iterations=state.get('last_valid_iterations')
        self.held_steps=state.get('held_steps',0)
        if (self.elapsed is not None and (type(self.elapsed) is not int or self.elapsed<0)
                or (self.last_valid_iterations is not None and
                    (type(self.last_valid_iterations) is not int or self.last_valid_iterations<0))
                or type(self.held_steps) is not int or self.held_steps<0
                or not all(math.isfinite(v) and v>=0 for v in (self.start_rate,self.previous_rate))):
            raise ValueError('Invalid saved capture-drag state')

    def observe_valid_solve(self,iterations):
        if self.config!=CAPTURE_DRAG_TRANSITION_V2:return
        if isinstance(iterations,bool) or int(iterations)!=iterations or iterations<0:
            raise ValueError('Invalid accepted solve iteration count')
        self.last_valid_iterations=int(iterations)

    def apply(self,requested_rate,captured_before,captured_after):
        if not math.isfinite(requested_rate) or requested_rate<0:
            raise ValueError('Invalid passive drag rate')
        if not captured_after:
            self.elapsed=None
        elif not captured_before:
            self.elapsed=0;self.start_rate=self.previous_rate
        if (self.config==CAPTURE_DRAG_TRANSITION_V2 and captured_before and captured_after
                and self.elapsed is not None and self.elapsed>0
                and (self.last_valid_iterations is None or
                     self.last_valid_iterations>self.config['maximum_newton_iterations'])):
            # Continue physical integration at the SAME passive damping until
            # the previous accepted solve is easy enough for another fade step.
            # Unknown feedback after an explicit mid-fade migration holds for
            # one valid step rather than assuming convergence was easy.
            self.held_steps+=1
            return self.previous_rate
        rate=float(requested_rate)
        if captured_after and self.elapsed is not None:
            fraction=min(1.,self.elapsed*self.dt/self.config['seconds'])
            if fraction<1.:
                # Log interpolation spans large damping ratios without a final
                # large jump. Both endpoints are nonnegative passive damping.
                rate=math.expm1((1.-fraction)*math.log1p(self.start_rate)+fraction*math.log1p(rate))
                if fraction==0.:rate=self.start_rate
                self.elapsed+=1
            else:self.elapsed=None
        self.previous_rate=rate
        return rate


RELEASE_CONTACT_DRAG_MODE='unheld_release_clear'
RELEASE_STEP_DRAG_MODE='unheld_release_step'
RELEASE_DRAG_MODES=(RELEASE_CONTACT_DRAG_MODE,RELEASE_STEP_DRAG_MODE)


def paper_drag_step(mode, free_rate, held_rate, captured_before, captured_after,
                    hand_contacts, pending=False):
    if mode=='always':
        return free_rate,False
    if mode=='unheld_only':
        return (held_rate if captured_after else free_rate),False
    if mode==RELEASE_STEP_DRAG_MODE:
        # Contact counts describe the previous valid frame. Defer the damping
        # jump on the attachment-removal frame only, then restore free damping
        # even if residual contacts persist. Indefinite deferral destabilized
        # the first bird fold while a one-frame delay helped the second fold.
        defer=bool(captured_before and not captured_after and hand_contacts)
        return (held_rate if captured_after or defer else free_rate),defer
    if mode!=RELEASE_CONTACT_DRAG_MODE:
        raise ValueError('Unknown passive paper-drag mode')
    if captured_after:
        return held_rate,False
    pending=bool(pending or captured_before)
    if not hand_contacts:
        pending=False
    return (held_rate if pending else free_rate),pending
