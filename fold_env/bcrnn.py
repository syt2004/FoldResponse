"""Trainable robomimic BC-RNN and identical streaming inference preprocessing.

The extra output estimates operation progress from observations/history. An
optional elapsed-operation-time feature disambiguates stationary demonstration
states; it does not trigger task transitions. No reference actions are supplied
to the deployed actor. The public physical action remains 56-D.
"""
import contextlib
import functools
import json
from pathlib import Path

import numpy as np
import torch

from fold_env.dataset_contracts import policy_control_contract, deployment_physics_contract

XYZ = [0, 1, 2, 28, 29, 30]
ROT = [3, 4, 5, 31, 32, 33]
FINGERS = list(range(6, 28)) + list(range(34, 56))
COMMAND_FINGERS = list(range(16,38))+list(range(54,76))


def phase_features(elapsed, frequencies):
    angles = np.asarray(elapsed,dtype=np.float32)*np.asarray(frequencies,dtype=np.float32)*(2*np.pi)
    return np.concatenate([np.sin(angles),np.cos(angles)],axis=-1).astype(np.float32)


def physical_shapes(saved):
    return {k:v for k,v in saved['shapes'].items() if k not in ('operation_time','operation_phase')}


@functools.lru_cache(maxsize=1)
def root_rest_transform():
    root=Path(__file__).resolve().parents[1]/'outputs/validation/sharpa_dynamics/left'
    meta=json.loads(root.with_suffix('.json').read_text())
    assert meta['root_body']==0, 'Goal-frame reconstruction expects the official first root body'
    with np.load(root.with_suffix('.npz')) as data:
        return data['body0_transform'].copy()


def observed_goal_frame(observation):
    """Recover the already observed crease frame from the kinematic wrist.

    Hands are encoded in crease coordinates; control targets contain the world
    pose of the kinematic floating wrist. The official root rest transform
    relates those two measured frames. No paper target shape is reconstructed.
    """
    if 'goal_world_frame' in observation:
        frame=np.asarray(observation['goal_world_frame'],dtype=np.float64)
        return frame.reshape(*frame.shape[:-1],4,4)
    hand=np.asarray(observation['hands'][...,:16],dtype=np.float64).reshape(*observation['hands'].shape[:-1],4,4)
    wrist=np.asarray(observation['control_targets'][...,:16],dtype=np.float64).reshape(*observation['control_targets'].shape[:-1],4,4)
    return (wrist@root_rest_transform())@np.linalg.inv(hand)


def transform_commands(command, goal_frame, to_world):
    result=np.array(command,copy=True)
    transform=goal_frame if to_world else np.linalg.inv(goal_frame)
    for offset in (0,38):
        wrist=np.asarray(command[...,offset:offset+16],dtype=np.float64).reshape(*command.shape[:-1],4,4)
        result[...,offset:offset+16]=(transform@wrist).reshape(*command.shape[:-1],16)
    return result


def causal_finger_median(prediction, initial, window=5, history=None):
    """Differentiable training counterpart of the deployed raw-target median.

    Positive affine output scaling commutes with the median, so normalized
    outputs can be filtered before the grouped and physical pinch losses.
    The LSTM still receives actual recorded observations, not filtered outputs.
    """
    if window == 1:
        return prediction
    if window < 1 or window % 2 != 1:
        raise ValueError('Finger median window must be positive and odd')
    fingers = prediction[...,COMMAND_FINGERS]
    prefix = (fingers[:,:0] if history is None else history[:,-(window-1):,COMMAND_FINGERS])
    if prefix.shape[1] < window-1:
        padding = initial[:,None].expand(-1,window-1-prefix.shape[1],-1)
        prefix = torch.cat([padding,prefix],dim=1)
    filtered = torch.cat([prefix,fingers],dim=1).unfold(1,window,1).median(dim=-1).values
    result = prediction.clone()
    result[...,COMMAND_FINGERS] = filtered
    return result


class PhaseMLP(torch.nn.Module):
    """Memoryless learned phase prior; recurrent-style API only for trainer reuse."""
    def __init__(self,shapes,hidden,output_dim):
        super().__init__()
        self.keys=[k for k in ('goal','operation_time','operation_phase') if k in shapes]
        size=sum(int(np.prod(shapes[k])) for k in self.keys)
        self.network=torch.nn.Sequential(torch.nn.Linear(size,hidden),torch.nn.SiLU(),
            torch.nn.Linear(hidden,hidden),torch.nn.SiLU(),torch.nn.Linear(hidden,hidden),torch.nn.SiLU(),
            torch.nn.Linear(hidden,output_dim),torch.nn.Tanh())

    def forward(self,obs_dict,rnn_init_state=None,return_state=False):
        value=self.network(torch.cat([obs_dict[k] for k in self.keys],dim=-1))
        state=(value.new_zeros((1,value.shape[0],1)),value.new_zeros((1,value.shape[0],1)))
        return (value,state) if return_state else value

    def forward_step(self,obs_dict,rnn_state=None):
        value,state=self.forward({k:v[:,None] for k,v in obs_dict.items()},return_state=True)
        return value[:,0],state


def make_model(shapes, device, hidden=128, output_dim=57, architecture='rnn'):
    from robomimic.config import config_factory
    from robomimic.algo import algo_factory
    import robomimic.utils.obs_utils as obs_utils
    config = config_factory('bc')
    with config.values_unlocked():
        config.algo.rnn.enabled = architecture == 'rnn'
        config.algo.rnn.open_loop = False
        config.algo.rnn.horizon = 2147483647
        config.algo.rnn.hidden_dim = hidden
        config.algo.rnn.num_layers = 1
        config.algo.actor_layer_dims = (hidden,)
        config.observation.modalities.obs.low_dim = list(shapes)
        config.observation.modalities.obs.rgb = []
        config.experiment.rollout.enabled = False
    obs_utils.initialize_obs_utils_with_config(config)
    model=algo_factory('bc', config, {k: tuple(v) for k, v in shapes.items()},output_dim,torch.device(device))
    if architecture == 'phase_mlp':
        model.nets['policy']=PhaseMLP(shapes,hidden,output_dim).to(device)
    elif architecture != 'rnn':
        raise ValueError('Unknown policy architecture')
    return model,config


def read_dataset(path, command_lookahead=20, joint_lookahead=None, command_frame='world', control_stride=1):
    import h5py
    if control_stride < 1 or int(control_stride) != control_stride:
        raise ValueError('Control stride must be a positive integer')
    result = {}
    with h5py.File(path, 'r') as f:
        contract = json.loads(f['data'].attrs['env_args'])
        per_episode = (contract.get('physical_contract_mode') == 'per_episode'
                       or f['data'].attrs.get('physical_contract_mode') == 'per_episode')
        if per_episode:
            from fold_env.dataset_contracts import resolve_control_contracts
            control, episode_contracts = resolve_control_contracts(f['data'], contract, control_stride)
            # Preserve env_kwargs and the different complete scene contracts.
            # Only the verified control units are common to the policy loader.
            contract = dict(contract, control_contract=control, episode_contracts=episode_contracts)
        else:
            control = contract['env_kwargs']
        for split in ('train', 'valid'):
            result[split] = []
            for name in f['mask/'+split][:]:
                name = name.decode()
                group = f['data/'+name]
                actions = group['actions'][:].astype(np.float32)
                goals = group['goal_index'][:]
                progress = np.zeros(len(actions), dtype=np.float32)
                event_completion = 'operation_done' in group
                future = np.arange(len(actions))
                joint_future = np.arange(len(actions))
                for goal in np.unique(goals):
                    indices = np.flatnonzero(goals == goal)
                    assert np.all(np.diff(indices) == 1)
                    if not event_completion:
                        progress[indices] = np.linspace(0, 1, len(indices))
                    future[indices] = np.minimum(indices+command_lookahead-1, indices[-1])
                    joint_future[indices] = np.minimum(indices+(joint_lookahead or command_lookahead)-1, indices[-1])
                if event_completion:
                    progress = group['operation_done'][:].astype(np.float32)
                # Sample before loading high-dimensional paper/hand states.
                # Keep each operation's first row and native future endpoints;
                # otherwise coarse labels or goal boundaries shift silently.
                keep=np.concatenate([np.flatnonzero(goals==g)[::control_stride] for g in np.unique(goals)])
                result[split].append(dict(name=name, source_rows=keep,
                                         obs={k: group['obs/'+k][keep].astype(np.float32)
                                         for k in group['obs']}, actions=actions[keep],
                                         progress=progress[keep], goals=goals[keep]))
                if per_episode:
                    result[split][-1].update(physics_contract=episode_contracts[name],
                        physical_dt=control['dt'], control_stride=control_stride,
                        policy_period_seconds=control['policy_period_seconds'])
                if event_completion:
                    # Raw events occur after one native step. A coarse command
                    # predicts a later control target, so its completion label
                    # must refer to that same future endpoint. Otherwise stride
                    # sampling usually drops every positive completion label.
                    result[split][-1]['instant_completion'] = progress[keep].copy()
                    result[split][-1]['command_completion'] = progress[future[keep]].copy()
                command_values = group['next_obs/control_targets'][:].astype(np.float32)
                commands = command_values[future[keep]].copy()
                for offset in (16, 54):
                    commands[:, offset:offset+22] = command_values[joint_future[keep], offset:offset+22]
                result[split][-1]['commands'] = commands
                # A coarse velocity label integrates the actual recorded
                # commands over the same interval as the policy update. It is
                # not the instantaneous action sampled at the interval start.
                from scipy.spatial.transform import Rotation
                current = result[split][-1]['obs']['control_targets']
                increments = []
                for offset in (0,38):
                    w0 = current[:,offset:offset+16].reshape(-1,4,4)
                    w1 = commands[:,offset:offset+16].reshape(-1,4,4)
                    increments.append(np.c_[w1[:,:3,3]-w0[:,:3,3],
                        Rotation.from_matrix(w1[:,:3,:3] @ w0[:,:3,:3].transpose(0,2,1)).as_rotvec(),
                        commands[:,offset+16:offset+38]-current[:,offset+16:offset+38]])
                result[split][-1]['coarse_velocities'] = (np.concatenate(increments,axis=1)/(
                    np.asarray(control['action_scale'])*command_lookahead*
                    control['dt'])).astype(np.float32)
                mixed = result[split][-1]['coarse_velocities'].copy()
                mixed[:,6:28] = commands[:,16:38]
                mixed[:,34:56] = commands[:,54:76]
                result[split][-1]['mixed_targets'] = mixed
                result[split][-1]['supervision'] = (group['supervision_mask'][keep].astype(np.float32)
                    if 'supervision_mask' in group else np.ones(len(keep), dtype=np.float32))
                if command_frame == 'goal':
                    record=result[split][-1]
                    frame=observed_goal_frame(record['obs'])
                    record['commands']=transform_commands(record['commands'],frame,False)
                    record['obs']['control_targets']=transform_commands(record['obs']['control_targets'],frame,False)
                elif command_frame != 'world':
                    raise ValueError('Unknown command frame')
    return result, contract


def normalization(episodes):
    stats = {}
    for key in episodes[0]['obs']:
        values = np.concatenate([e['obs'][key] for e in episodes])
        stats[key] = dict(mean=values.mean(0), std=np.maximum(values.std(0), .03))
    actions = np.concatenate([e['actions'][e['supervision'] > 0] for e in episodes])
    peaks = np.max(abs(actions), axis=0)
    scale = np.maximum(peaks * 1.1, .03).astype(np.float32)
    # Constant, inactive joints get exactly zero commands, as in all train data.
    active = (peaks > 1e-8).astype(np.float32)
    return stats, scale, active


def normalized(obs, stats, device, clip=None, position_only=False, conditioning='full'):
    values = {k:(v-stats[k]['mean'])/stats[k]['std'] for k,v in obs.items()}
    if position_only:
        # Omit instantaneous impact velocities consistently in train/deploy.
        # Actual poses, paper geometry, creases and assistance state remain.
        paper = values['paper'].copy()
        # Legacy observations store one crease angle per material point;
        # shared observations store its sine/cosine pair. Use the material
        # sample count when present rather than guessing from divisibility.
        width = 7
        if 'material_uv' in values:
            uv_width = values['material_uv'].shape[-1]
            if not uv_width or uv_width % 2:
                raise ValueError('Invalid material sample encoding')
            samples = uv_width // 2
            width, remainder = divmod(paper.shape[-1], samples)
            if remainder or width not in (7, 8):
                raise ValueError('Paper observation does not match material samples')
        paper.reshape(*paper.shape[:-1], -1, width)[..., 3:6] = 0.
        hands = values['hands'].copy()
        hands[..., -44:] = 0.
        values.update(paper=paper, hands=hands)
    if clip is not None:
        values = {k:np.clip(v,-clip,clip) for k,v in values.items()}
    if conditioning == 'goal_time':
        values = {k:(v if k in ('goal','operation_time','operation_phase') else np.zeros_like(v)) for k,v in values.items()}
    elif conditioning != 'full':
        raise ValueError('Unknown policy conditioning')
    return {k:torch.as_tensor(v,dtype=torch.float32,device=device) for k,v in values.items()}


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def command_velocity(current, command, action_scale, seconds, joint_seconds=None):
    """Convert a learned absolute command to the unchanged bounded velocity API."""
    from scipy.spatial.transform import Rotation
    if not np.isfinite(command).all() or seconds <= 0:
        raise ValueError('Invalid command or control horizon')
    values = []
    for offset in (0, 38):
        w0 = current[offset:offset+16].reshape(4, 4)
        w1 = command[offset:offset+16].reshape(4, 4)
        u, _, vh = np.linalg.svd(w1[:3, :3])
        rot = u @ np.diag([1., 1., np.linalg.det(u @ vh)]) @ vh
        values.extend(np.r_[w1[:3, 3]-w0[:3, 3],
            Rotation.from_matrix(rot @ w0[:3, :3].T).as_rotvec(),
            command[offset+16:offset+38]-current[offset+16:offset+38]])
    durations = np.tile(np.r_[np.full(6,seconds),np.full(22,seconds if joint_seconds is None else joint_seconds)],2)
    if np.any(durations <= 0) or not np.isfinite(durations).all():
        raise ValueError('Invalid command horizons')
    action = np.array(values)/(np.asarray(action_scale)*durations)
    # Common scaling preserves bimanual coordination at the velocity envelope.
    return action/max(1., float(abs(action).max()))


class Actor:
    """Streaming policy; per-episode deployment requires an explicit runtime contract."""
    def __init__(self, checkpoint, device='cpu', *, deployment_episode=None, deployment_physics=None):
        saved = checkpoint if isinstance(checkpoint, dict) else torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.saved = saved
        self.control_contract = policy_control_contract(saved['contract'], saved.get('control_stride', 1))
        self.deployment_episode = deployment_episode
        self.deployment_physics_contract = deployment_physics_contract(saved['contract'],
            episode=deployment_episode, actual_physics=deployment_physics)
        # robomimic prints its configuration. Keep IPC stdout strictly binary.
        import sys
        with contextlib.redirect_stdout(sys.stderr):
            self.model, _ = make_model(saved['shapes'], device, saved['hidden'], saved.get('output_dim', 57),saved.get('architecture','rnn'))
        self.model.deserialize(saved['model'])
        self.model.set_eval()
        self.device, self.state = device, None
        self.stage_experts = []
        for entry in saved.get('stage_experts', []):
            expert = Actor(entry['checkpoint'], device, deployment_episode=deployment_episode,
                           deployment_physics=deployment_physics)
            if expert.saved['contract'] != saved['contract'] or expert.saved['shapes'] != saved['shapes']:
                raise ValueError('Stage policies must use the same physical and observation interface')
            if expert.stage_experts or int(entry['start_operation']) < 1:
                raise ValueError('Invalid or nested stage policy')
            delay = int(entry.get('delay_steps',0))
            if delay < 0:
                raise ValueError('Stage delay cannot be negative')
            self.stage_experts.append((int(entry['start_operation']), delay, expert))
        if [i for i,_,_ in self.stage_experts] != sorted(set(i for i,_,_ in self.stage_experts)):
            raise ValueError('Stage policies must be ordered and distinct')
        self.trajectory_prior = None
        if saved.get('trajectory_prior') is not None:
            prior = Actor(saved['trajectory_prior']['checkpoint'], device,
                          deployment_episode=deployment_episode, deployment_physics=deployment_physics)
            if (prior.trajectory_prior is not None or prior.stage_experts or
                    prior.saved.get('conditioning') != 'goal_time'):
                raise ValueError('The trajectory prior must be a separate learned goal/time policy')
            if physical_shapes(prior.saved) != physical_shapes(saved):
                raise ValueError('Prior physical observation mismatch')
            for key in ('contract','control_stride','output_mode'):
                if prior.saved[key] != saved[key]:
                    raise ValueError('Prior interface mismatch: '+key)
            bound = np.asarray(saved['trajectory_prior']['physical_correction_bound'],dtype=np.float64)
            if bound.shape != (56,) or not np.isfinite(bound).all() or np.any(bound < 0):
                raise ValueError('Invalid prior correction envelope')
            self.trajectory_prior = prior
            self.prior_bound = bound
        self.reset()

    def reset(self):
        self.state = None
        self.operation_steps, self.last_goal = 0, None
        self.previous_action = np.zeros(56, dtype=np.float64)
        self.control_tick, self.cached_output, self.tick_goal = 0, None, None
        self.finger_history, self.filtered_fingers = None, None
        self.stage_index, self.stage_goal = -1, None
        self.stage_steps = 0
        for _, _, expert in self.stage_experts:
            expert.reset()
        if self.trajectory_prior is not None:
            self.trajectory_prior.reset()

    @torch.inference_mode()
    def act(self, observation):
        if self.stage_goal is None or not np.array_equal(self.stage_goal, observation['goal']):
            self.stage_index += 1
            self.stage_goal = observation['goal'].copy()
            self.stage_steps = 0
        answer = self._act_base(observation)
        for index, delay, expert in self.stage_experts:
            # All recurrent states see the complete actual history, even before
            # their stage is selected. No state, action tape or teacher is replayed.
            alternative = expert.act(observation)
            if self.stage_index > index or (self.stage_index == index and self.stage_steps >= delay):
                answer = alternative
        if self.trajectory_prior is not None:
            prior_action, prior_progress = self.trajectory_prior.act(observation)
            stride = self.saved.get('control_stride',1)
            remaining = stride-(self.control_tick-1)%stride
            contract = self.control_contract
            envelope = self.prior_bound/(np.asarray(contract['action_scale'])*remaining*contract['dt'])
            action = prior_action+np.clip(answer[0]-prior_action,-envelope,envelope)
            answer = np.clip(action,-1.,1.), prior_progress
        self.stage_steps += 1
        return answer

    @torch.inference_mode()
    def _act_base(self, observation):
        world_control=observation['control_targets']
        goal_frame=None
        if self.saved.get('command_frame','world') == 'goal':
            goal_frame=observed_goal_frame(observation)
            observation=dict(observation,control_targets=transform_commands(world_control,goal_frame,False))
        stride = self.saved.get('control_stride', 1)
        if self.tick_goal is None or not np.array_equal(self.tick_goal, observation['goal']):
            self.control_tick = 0
            self.tick_goal = observation['goal'].copy()
        if self.saved.get('time_input', False):
            if self.last_goal is None or not np.array_equal(self.last_goal, observation['goal']):
                self.operation_steps = 0
                self.last_goal = observation['goal'].copy()
            elapsed = self.operation_steps*self.control_contract['dt']
            limits = self.saved.get('operation_time_limits_s')
            if limits is not None:
                if self.saved.get('conditioning') != 'goal_time' or self.stage_index >= len(limits):
                    raise ValueError('Terminal time bounds require a covered goal/time prior')
                # A learned movement primitive holds its terminal prediction
                # instead of extrapolating periodic features beyond training.
                elapsed = min(elapsed, float(limits[self.stage_index]))
            observation = dict(observation, operation_time=np.array([elapsed], dtype=np.float32))
            self.operation_steps += 1
            if self.saved.get('phase_frequencies'):
                observation['operation_phase'] = phase_features(observation['operation_time'],self.saved['phase_frequencies'])
        if {k: list(np.shape(v)) for k, v in observation.items()} != self.saved['shapes']:
            raise ValueError('Policy observation schema mismatch')
        if self.control_tick % stride == 0:
            obs = normalized(observation, self.saved['stats'], self.device, self.saved.get('observation_clip'),
                             self.saved.get('position_only', False), self.saved.get('conditioning','full'))
            output, self.state = self.model.nets['policy'].forward_step(
                {k: v[None] for k, v in obs.items()}, rnn_state=self.state)
            self.cached_output = output[0].cpu().numpy()
        output = self.cached_output
        if self.saved.get('output_mode', 'velocity') == 'command':
            command = (output[:76]*self.saved['output_scale']*self.saved['active']
                       +self.saved['output_mean'])
            window = self.saved.get('finger_target_median', 1)
            if window > 1:
                if window % 2 != 1:
                    raise ValueError('Finger target median window must be odd')
                ids = list(range(16,38))+list(range(54,76))
                if self.finger_history is None:
                    self.finger_history = [observation['control_targets'][ids].copy()
                                           for _ in range(window-1)]
                if self.control_tick % stride == 0:
                    self.finger_history.append(command[ids].copy())
                    self.finger_history = self.finger_history[-window:]
                    self.filtered_fingers = np.median(np.stack(self.finger_history),axis=0)
                command[ids] = self.filtered_fingers
            contract = self.control_contract
            # With coarse policy updates, reach the predicted next-tick pose
            # over the remaining physical substeps. This uses live commands,
            # not a stored demonstration action sequence.
            horizon = ((stride-self.control_tick % stride)*contract['dt'] if stride > 1
                       else self.saved['command_seconds'])
            joint_horizon = horizon if stride > 1 else self.saved.get('joint_command_seconds')
            if goal_frame is not None:
                command=transform_commands(command,goal_frame,True)
            action = command_velocity(world_control, command,
                                      contract['action_scale'], horizon, joint_horizon)
        elif self.saved.get('output_mode') == 'mixed':
            value = output[:56]*self.saved['output_scale']*self.saved['active']+self.saved['output_mean']
            action = value.copy()
            contract = self.control_contract
            horizon = (stride-self.control_tick % stride)*contract['dt']
            for hi,offset in enumerate((0,38)):
                ids = slice(hi*28+6,hi*28+28)
                action[ids] = ((value[ids]-observation['control_targets'][offset+16:offset+38]) /
                               (np.asarray(contract['action_scale'])[ids]*horizon))
            action /= max(1.,float(abs(action).max()))
        else:
            action = output[:56] * self.saved['output_scale'] * self.saved['active']
        action = np.clip(action, -1, 1)
        if self.saved.get('action_slew') is not None:
            slew = np.asarray(self.saved['action_slew'], dtype=np.float64)
            if slew.shape != (56,) or not np.isfinite(slew).all() or np.any(slew <= 0):
                raise ValueError('Invalid deployed action slew limits')
            action = self.previous_action + np.clip(action-self.previous_action, -slew, slew)
        self.previous_action = action.copy()
        self.control_tick += 1
        return action, float((output[-1]+1)/2)
