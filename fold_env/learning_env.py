"""Goal-conditioned observations for policy rollouts."""

from fold_env.crease_history import CreaseHistory
from fold_env.tasks import GoalObservation, GoalScheduler, MaterialSampler


class LearningEnv:
    def __init__(self, physical_env, goals=None, sample_uv=None, *, task=None):
        self.env, self.goals, self.task = physical_env, goals, task
        if task is not None:
            if goals is not None or sample_uv is not None:
                raise ValueError('Pass either an origami task or explicit goals and samples')
            sample_uv = task.sample_uv
        elif not goals or sample_uv is None:
            raise ValueError('Goals and material samples are required')
        rest, faces = physical_env.c['paper_rest'], physical_env.c['paper_faces']
        self.sampler = MaterialSampler(rest, faces, sample_uv)
        self.encoder = GoalObservation(self.sampler)
        self.crease = CreaseHistory(rest, faces, sample_uv)
        resume = physical_env.c['resume']
        if resume is not None and 'crease_history' in resume:
            self.crease.restore(resume['crease_history'])
        else:
            for p in ([] if resume is None else resume['paper_states'][1:]):
                self.crease.update(p)
        self.initial_history = self.crease.rest_angles.copy()
        self.env.observers.append(lambda obs: self.crease.update(obs['paper_positions']))
        self.last_raw = None

    def shared_observation(self, raw, goal, operation_index, operation_count):
        """Online counterpart of the shared multi-task offline schema.

        Handoff intent is supplied by the declared task, not a teacher clock.
        Existing single-task observation behavior is preserved unless called.
        """
        from fold_env.multitask_data import augment_observation, handoff_condition
        if not 0 <= operation_index < operation_count:
            raise ValueError('Invalid operation index/count')
        profile = self.env.grasp_assist.config.get('scored_paper') if self.env.grasp_assist else None
        if profile is None:
            raise ValueError('Shared v1 schema requires the declared scored-paper scene')
        base = self.encoder.encode(raw, goal, self.crease.features())
        return augment_observation(base, goal, self.sampler.uv, profile['segments'],
                                   handoff_condition(operation_index, operation_count))

    def reset(self):
        raw, info = self.env.reset()
        self.crease.restore(self.initial_history)
        if self.task is not None:
            self.goals = [self.task.goal(i, before) for i,before in enumerate(self.task.arrays['states'][:-1])]
            self.goals[0] = self.task.goal(0, self.sampler.sample(raw['paper_positions']))
        self.env.set_assist_goal(self.goals[0], self.sampler.uv)
        self.scheduler = GoalScheduler(self.goals)
        self.last_raw = raw
        self.done = False
        return self.encoder.encode(raw, self.goals[0], self.crease.features()), info

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset learning episode before stepping')
        frame = self.env.world.frame()
        goal_index = self.scheduler.index
        raw, _, terminated, truncated, info = self.env.step(action)
        self.last_raw = raw
        if terminated:
            status = dict(completed=False, timed_out=False)
        else:
            final_goal = self.scheduler.index == len(self.goals)-1
            # A held shape is not a finished demo. Intermediate folds may keep
            # gripping a selected layer; only the final goal requires release.
            released = not final_goal or sum(self.env.grasp_holds().values()) == 0
            status = self.scheduler.update(self.sampler.sample(raw['paper_positions']),
                                           self.sampler.sample(raw['paper_velocity']),
                                           can_transition=released)
            if self.task is not None and status['transitioned'] and not status['completed']:
                self.goals[self.scheduler.index] = self.task.goal(
                    self.scheduler.index, self.sampler.sample(raw['paper_positions']))
        self.done = terminated or truncated or status['completed'] or status['timed_out']
        next_index = min(self.scheduler.index, len(self.goals)-1)
        self.env.set_assist_goal(self.goals[next_index], self.sampler.uv)
        obs = self.encoder.encode(raw, self.goals[next_index], self.crease.features())
        return obs, self.done, dict(info, **status, goal_index=goal_index,
                                    next_goal_index=next_index, frame=frame,
                                    next_frame=self.env.world.frame(),
                                    physics_ok=not terminated, horizon_reached=truncated)
