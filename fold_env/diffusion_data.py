"""Whole-work-balanced action chunks from immutable physical demonstrations.

The cache retains native row provenance. Observation histories and target chunks
never cross a goal boundary; endpoints are repeated rather than borrowing the
next goal's actions. No held-out robot demonstrations are loaded.
"""
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from fold_env.bcrnn import transform_commands
from fold_env.observation_history import observation_offsets as checked_observation_offsets


def finger_transition_rows(commands, boundaries, horizon):
    """Training rows around actual commanded opening/closing transitions.

    Each side is detected separately so one held hand does not hide the other
    hand's transition. These are existing demonstration rows, not new labels.
    Future commands are used only to select training windows, never at rollout.
    """
    commands = np.asarray(commands)
    if commands.ndim != 2 or commands.shape[1] != 76:
        raise ValueError('Finger transition sampling requires 76-D commands')
    peaks = np.stack([np.abs(commands[:, o+16:o+38]).max(-1) for o in (0, 38)], -1)
    closed = peaks > np.deg2rad(45.)
    before, after = min(16, max(1, horizon//2)), 4
    result = []
    for lo, hi in boundaries:
        change = np.diff(closed[lo:hi].astype(np.int8), axis=0)
        rows = []
        for sign in (1, -1):
            centers = np.flatnonzero(np.any(change == sign, axis=1)) + lo + 1
            selected = [np.arange(max(lo, t-before), min(hi, t+after+1)) for t in centers]
            rows.append(np.unique(np.concatenate(selected)) if selected else np.empty(0, np.int64))
        result.append(rows)
    return result


FINGER_ONSET_DEFINITION='per_joint_absolute_command_motion_v2'


def finger_motion_states(commands, current_commands, threshold_degrees=.2):
    """Per-hand closing/opening from ANY joint, including staged releases.

    Comparing only hand maxima misses index release while a flexed thumb keeps
    the maximum unchanged. These are sampling/diagnostic labels, never inputs.
    """
    commands=np.asarray(commands);current_commands=np.asarray(current_commands)
    if commands.ndim!=2 or commands.shape[1]!=76 or commands.shape!=current_commands.shape:
        raise ValueError('Finger motion requires paired 76-D current/future commands')
    change=np.stack([np.abs(commands[:,s+16:s+38])-np.abs(current_commands[:,s+16:s+38])
        for s in (0,38)],axis=1)
    threshold=np.deg2rad(threshold_degrees)
    return (change>threshold).any(-1),(change<-threshold).any(-1)


def finger_onset_rows(commands, current_commands, boundaries):
    """Neighborhoods of first joint motion, not delayed hand-maximum motion."""
    states=finger_motion_states(commands,current_commands)
    result=[]
    for lo,hi in boundaries:
        pair=[]
        for state in states:
            active=state[lo:hi]
            previous=np.r_[np.zeros((1,2),bool),active[:-1]]
            centers=np.flatnonzero(np.any(active&~previous,axis=1))+lo
            ranges=[np.arange(max(lo,t-4),min(hi,t+5)) for t in centers]
            pair.append(np.unique(np.concatenate(ranges)) if ranges else np.empty(0,np.int64))
        result.append(pair)
    return result


def command_rows(goals, stride):
    starts = np.r_[0, np.flatnonzero(np.diff(goals)) + 1]
    ends = np.r_[starts[1:], len(goals)]
    rows, future, boundaries = [], [], []
    offset = 0
    for start, end in zip(starts, ends):
        take = np.arange(start, end, stride)
        rows.extend(take)
        future.extend(np.minimum(take + stride - 1, end - 1))
        boundaries.append([offset, offset + len(take)])
        offset += len(take)
    return np.asarray(rows), np.asarray(future), boundaries


def read_rows(dataset, rows, block=4096):
    """Read contiguous compressed HDF5 chunks, not expensive large point selections."""
    result = np.empty((len(rows), *dataset.shape[1:]), dataset.dtype)
    for start in range(0, len(dataset), block):
        lo, hi = np.searchsorted(rows, [start, start + block])
        if hi > lo:
            result[lo:hi] = dataset[start:start + block][rows[lo:hi] - start]
    return result


def canonical_observation(obs):
    result = {k: np.asarray(v, np.float32) for k, v in obs.items() if k != 'goal_world_frame'}
    frame = np.asarray(obs['goal_world_frame']).reshape(*obs['goal_world_frame'].shape[:-1], 4, 4)
    result['control_targets'] = transform_commands(result['control_targets'], frame, False)
    return result


def build_cache(dataset_dir, output, stride, *, reference=None):
    import h5py
    source, output = Path(dataset_dir), Path(output)
    manifest = json.loads((source / 'manifest.json').read_text())
    path = source / 'demonstrations.hdf5'
    identity = dict(dataset_sha256=manifest['dataset_sha256'], size=path.stat().st_size,
                    mtime_ns=path.stat().st_mtime_ns, stride=stride, schema=1)
    # Copies can acquire a new timestamp. Only reuse the original identity
    # after checking the bytes against the released branch contract.
    if reference is not None and identity != reference:
        import hashlib
        if dict(identity, mtime_ns=reference['mtime_ns']) != reference:
            raise ValueError('Dataset or stride differs from the response branches')
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != reference['dataset_sha256']:
                raise ValueError('Copied dataset failed SHA-256 verification')
        identity = reference.copy()
    output.mkdir(parents=True, exist_ok=True)
    index_path = output / 'index.json'
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if index['identity'] != identity:
            raise ValueError('Cache source or control stride changed; use a new cache directory')
        return index
    ready = json.loads((source / 'readiness.json').read_text())
    if not ready['ready']:
        raise ValueError('Dataset readiness failed')
    index = dict(identity=identity, episodes=[], train_works=manifest['train_works'])
    with h5py.File(path, 'r') as f:
        for split in ('train', 'valid'):
            for encoded_name in f['mask/' + split][:]:
                name = encoded_name.decode()
                g = f['data/' + name]
                work = g.attrs['task']
                if work not in manifest['train_works']:
                    raise ValueError('Held-out demonstration cannot enter the cache')
                episode_dir = output / name
                metadata_path = episode_dir / 'metadata.json'
                if metadata_path.exists():
                    meta = json.loads(metadata_path.read_text())
                    if meta['identity'] != identity or meta['split'] != split:
                        raise ValueError('Incomplete cache belongs to another source')
                    index['episodes'].append(meta)
                    continue
                episode_dir.mkdir(exist_ok=True)
                goals = g['goal_index'][:]
                rows, future, boundaries = command_rows(goals, stride)
                obs = {k: read_rows(v, rows).astype(np.float32) for k, v in g['obs'].items()}
                frame = obs['goal_world_frame'].reshape(-1, 4, 4)
                # A predicted sequence is represented in the current goal frame.
                for start, end in boundaries:
                    if not np.allclose(frame[start:end], frame[start], atol=2e-6):
                        raise ValueError('Moving goal frames require per-window command conversion')
                commands = read_rows(g['next_obs/control_targets'], future).astype(np.float32)
                commands = transform_commands(commands, frame, False)
                canonical = canonical_observation(obs)
                keys = sorted(canonical)
                shapes = {k: canonical[k].shape[1] for k in keys}
                if 'shapes' in index and shapes != index['shapes']:
                    raise ValueError('Mixed observation schema')
                index['shapes'] = shapes
                arrays = dict(observations=np.concatenate([canonical[k] for k in keys], axis=-1),
                              commands=commands, completion=read_rows(g['operation_done'], future),
                              native_rows=rows, command_endpoint_rows=future)
                for key, value in arrays.items():
                    temp = episode_dir / (key + '.tmp.npy')
                    np.save(temp, value)
                    temp.replace(episode_dir / (key + '.npy'))
                meta = dict(identity=identity, name=name, task=work, split=split, boundaries=boundaries,
                            rows=len(rows), shapes=shapes, source_run=g.attrs['source_run'],
                            prefix_group=g.attrs['prefix_group'],
                            physics_contract=json.loads(g.attrs['physics_contract']))
                metadata_path.write_text(json.dumps(meta, indent=2) + '\n')
                index['episodes'].append(meta)
                print(json.dumps(dict(cached=name, work=work, split=split, rows=len(rows))), flush=True)
        index['environment'] = json.loads(f['data'].attrs['env_args'])
    if 'shapes' not in index:
        index['shapes'] = index['episodes'][0]['shapes']
    if set(e['task'] for e in index['episodes'] if e['split'] == 'train') != set(index['train_works']):
        raise ValueError('Shared training must cover every training work')
    index_path.write_text(json.dumps(index, indent=2) + '\n')
    return index


class ChunkData:
    def __init__(self, directory, observation_steps, horizon, action_representation='absolute', start_sampling_probability=0.,
                 transition_sampling_probability=0.,onset_sampling_probability=0.,observation_offsets=None):
        self.directory = Path(directory)
        self.index = json.loads((self.directory / 'index.json').read_text())
        self.observation_steps, self.horizon = observation_steps, horizon
        self.history_offsets=checked_observation_offsets(observation_steps,observation_offsets)
        if action_representation not in ('absolute','delta_command'):
            raise ValueError('Unknown action representation')
        self.action_representation=action_representation
        if not 0<=start_sampling_probability<=.9:
            raise ValueError('Start sampling probability must leave room for 10% release windows')
        self.start_sampling_probability=float(start_sampling_probability)
        if not 0 <= transition_sampling_probability <= .9-start_sampling_probability:
            raise ValueError('Training phase probabilities exceed the available sampling mass')
        self.transition_sampling_probability=float(transition_sampling_probability)
        if not 0<=onset_sampling_probability<=.9-start_sampling_probability-transition_sampling_probability:
            raise ValueError('Onset sampling exceeds remaining probability')
        self.onset_sampling_probability=float(onset_sampling_probability)
        self.control_offset=sum(n for k,n in sorted(self.index['shapes'].items()) if k<'control_targets')
        self.records = []
        self.groups = {'train': {}, 'valid': {}}
        for meta in self.index['episodes']:
            record = dict(meta)
            for key in ('observations', 'commands', 'completion'):
                record[key] = np.load(self.directory / meta['name'] / (key + '.npy'), mmap_mode='r')
            if self.transition_sampling_probability and meta['split']=='train':
                record['finger_transitions']=finger_transition_rows(record['commands'],record['boundaries'],horizon)
            if self.onset_sampling_probability and meta['split']=='train':
                record['finger_onsets']=finger_onset_rows(record['commands'],
                    record['observations'][:,self.control_offset:self.control_offset+76],record['boundaries'])
            self.groups[meta['split']].setdefault(meta['task'], []).append(len(self.records))
            self.records.append(record)

    @contextmanager
    def fixed_forecast_sampling(self):
        """Keep historical offline forecast windows fixed across onset curricula."""
        old=getattr(self,'onset_sampling_probability',0.)
        self.onset_sampling_probability=0.
        try:yield
        finally:self.onset_sampling_probability=old

    def statistics(self):
        sums, squares, count = None, None, 0
        amin, amax = None, None
        for record in self.records:
            if record['split'] != 'train':
                continue
            x = np.asarray(record['observations'], np.float64)
            if sums is None:
                sums, squares = np.zeros(x.shape[-1]), np.zeros(x.shape[-1])
            sums += x.sum(0)
            squares += np.square(x).sum(0)
            count += len(x)
            if self.action_representation=='absolute':
                candidates=[record['commands']]
            else:
                candidates=[np.zeros((1,76),np.float32)]
                for lo,hi in record['boundaries']:
                    t=np.arange(lo,hi)
                    anchor=record['observations'][t,self.control_offset:self.control_offset+76]
                    candidates.append(record['commands'][t]-anchor)
                    # Later targets are incremental changes; terminal padding
                    # is zero motion, and differences never cross goal boundaries.
                    if hi-lo>1:
                        candidates.append(np.diff(record['commands'][lo:hi],axis=0))
            for a in candidates:
                amin = a.min(0) if amin is None else np.minimum(amin, a.min(0))
                amax = a.max(0) if amax is None else np.maximum(amax, a.max(0))
        mean = sums / count
        return dict(obs_mean=mean.astype(np.float32),
                    obs_std=np.maximum(np.sqrt(np.maximum(squares/count - mean**2, 0)), .03).astype(np.float32),
                    action_mean=((amin+amax)/2).astype(np.float32),
                    action_scale=np.maximum((amax-amin)/2, .03).astype(np.float32),
                    action_active=(amax-amin > 1e-7).astype(np.float32))

    def sample(self, rng, batch, split='train'):
        works = sorted(self.groups[split])
        observations, commands, completion, sampled_works = [], [], [], []
        for _ in range(batch):
            work = works[int(rng.integers(len(works)))]
            indices = self.groups[split][work]
            record = self.records[indices[int(rng.integers(len(indices)))]]
            segment=int(rng.integers(len(record['boundaries'])))
            lo, hi = record['boundaries'][segment]
            # Include release endpoints often enough to train the completion head.
            phase=rng.random()
            if phase<.1:
                t=int(rng.integers(max(lo,hi-3),hi))
            elif split=='train' and phase<.1+self.start_sampling_probability:
                t=int(rng.integers(lo,min(lo+3,hi)))
            elif split=='train' and phase<.1+self.start_sampling_probability+getattr(self,'transition_sampling_probability',0.):
                choices=record['finger_transitions'][segment]
                kind=int(rng.integers(2))
                rows=choices[kind] if len(choices[kind]) else choices[1-kind]
                t=int(rows[rng.integers(len(rows))]) if len(rows) else int(rng.integers(lo,hi))
            elif split=='train' and phase<.1+self.start_sampling_probability+getattr(self,'transition_sampling_probability',0.)+getattr(self,'onset_sampling_probability',0.):
                choices=record['finger_onsets'][segment];kind=int(rng.integers(2))
                rows=choices[kind] if len(choices[kind]) else choices[1-kind]
                t=int(rows[rng.integers(len(rows))]) if len(rows) else int(rng.integers(lo,hi))
            else:
                t=int(rng.integers(lo,hi))
            history = np.maximum(t+np.asarray(getattr(self,'history_offsets',tuple(range(1-self.observation_steps,1)))),lo)
            future = np.minimum(np.arange(t, t+self.horizon), hi-1)
            observations.append(record['observations'][history])
            command=record['commands'][future]
            if self.action_representation=='delta_command':
                anchor=record['observations'][t,self.control_offset:self.control_offset+76]
                command=np.diff(np.concatenate([anchor[None],command]),axis=0)
            commands.append(command)
            completion.append(record['completion'][t])
            sampled_works.append(work)
        return np.stack(observations), np.stack(commands), np.asarray(completion, np.float32), sampled_works


class DeviceChunkData:
    """Keep the 10 Hz state cache on GPU; balanced sampling is vectorized there."""
    def __init__(self, data, stats, device):
        import torch
        self.data,self.device=data,device
        self.history_offsets=torch.tensor(getattr(data,'history_offsets',tuple(range(1-data.observation_steps,1))),device=device)
        self.buffers={}
        normal={k:torch.as_tensor(v,device=device) for k,v in stats.items()}
        width=sum(data.index['shapes'].values())
        for split in ('train','valid'):
            records=[r for r in data.records if r['split']==split]
            count=sum(r['rows'] for r in records)
            obs=torch.empty((count,width),device=device)
            commands=torch.empty((count,76),device=device)
            completion=torch.empty(count,device=device)
            anchors=torch.empty((count,76),device=device) if data.action_representation=='delta_command' else None
            segments=[];probabilities=[];names=[];offset=0;transition_rows=[];onset_rows=[]
            works=sorted(data.groups[split]);work_ids=[]
            for record in records:
                end=offset+record['rows']
                x=torch.tensor(np.asarray(record['observations']),device=device)
                obs[offset:end]=((x-normal['obs_mean'])/normal['obs_std']).clamp(-10,10)
                y=torch.tensor(np.asarray(record['commands']),device=device)
                if anchors is not None:
                    anchors[offset:end]=x[:,data.control_offset:data.control_offset+76]
                    commands[offset:end]=y
                else:
                    commands[offset:end]=(y-normal['action_mean'])/normal['action_scale']
                completion[offset:end]=torch.tensor(np.asarray(record['completion']),device=device)
                weight=1/(len(works)*len(data.groups[split][record['task']])*len(record['boundaries']))
                for si,(lo,hi) in enumerate(record['boundaries']):
                    segments.append([lo+offset,hi+offset]);probabilities.append(weight)
                    work_ids.append(works.index(record['task']))
                    if split=='train' and getattr(data,'transition_sampling_probability',0.):
                        choices=record['finger_transitions'][si]
                        # Missing phases fall back within this same segment;
                        # never change the work/episode/operation distribution.
                        transition_rows.append([((choices[k] if len(choices[k]) else choices[1-k])+offset)
                                                if len(choices[k]) or len(choices[1-k]) else np.arange(lo+offset,hi+offset)
                                                for k in range(2)])
                    if split=='train' and getattr(data,'onset_sampling_probability',0.):
                        choices=record['finger_onsets'][si]
                        onset_rows.append([((choices[k] if len(choices[k]) else choices[1-k])+offset)
                                           if len(choices[k]) or len(choices[1-k]) else np.arange(lo+offset,hi+offset)
                                           for k in range(2)])
                offset=end
            self.buffers[split]=dict(obs=obs,commands=commands,completion=completion,anchors=anchors,
                segments=torch.tensor(segments,device=device),probabilities=torch.tensor(probabilities,device=device),
                work_ids=torch.tensor(work_ids,device=device),works=works)
            if transition_rows:
                counts=np.asarray([[len(x) for x in pair] for pair in transition_rows])
                table=np.zeros((len(transition_rows),2,int(counts.max())),np.int64)
                for i,pair in enumerate(transition_rows):
                    for k,rows in enumerate(pair):table[i,k,:len(rows)]=rows
                self.buffers[split].update(transition_rows=torch.tensor(table,device=device),
                    transition_counts=torch.tensor(counts,device=device))
            if onset_rows:
                counts=np.asarray([[len(x) for x in pair] for pair in onset_rows])
                table=np.zeros((len(onset_rows),2,int(counts.max())),np.int64)
                for i,pair in enumerate(onset_rows):
                    for k,rows in enumerate(pair):table[i,k,:len(rows)]=rows
                self.buffers[split].update(onset_rows=torch.tensor(table,device=device),
                    onset_counts=torch.tensor(counts,device=device))
        self.normal=normal

    def sample(self,batch,split='train'):
        import torch
        record=self.buffers[split]
        ids=torch.multinomial(record['probabilities'],batch,replacement=True)
        bounds=record['segments'][ids];lo,hi=bounds[:,0],bounds[:,1]
        phase=torch.rand(batch,device=self.device)
        terminal=phase<.1
        start=(phase>=.1)&(phase<.1+getattr(self.data,'start_sampling_probability',0.)) if split=='train' else torch.zeros_like(terminal)
        lower=torch.where(terminal,torch.maximum(lo,hi-3),lo)
        upper=torch.where(start,torch.minimum(lo+3,hi),hi)
        t=lower+(torch.rand(batch,device=self.device)*(upper-lower)).long()
        probability=getattr(self.data,'transition_sampling_probability',0.)
        if split=='train' and probability:
            begin=.1+self.data.start_sampling_probability
            selected=(phase>=begin)&(phase<begin+probability)
            kind=torch.randint(2,(batch,),device=self.device)
            counts=record['transition_counts'][ids,kind]
            column=(torch.rand(batch,device=self.device)*counts).long()
            transition=record['transition_rows'][ids,kind,column]
            t=torch.where(selected,transition,t)
        probability=getattr(self.data,'onset_sampling_probability',0.)
        if split=='train' and probability:
            begin=.1+self.data.start_sampling_probability+self.data.transition_sampling_probability
            selected=(phase>=begin)&(phase<begin+probability)
            kind=torch.randint(2,(batch,),device=self.device)
            counts=record['onset_counts'][ids,kind]
            column=(torch.rand(batch,device=self.device)*counts).long()
            t=torch.where(selected,record['onset_rows'][ids,kind,column],t)
        history=torch.maximum(t[:,None]+self.history_offsets,lo[:,None])
        future=torch.minimum(t[:,None]+torch.arange(self.data.horizon,device=self.device),hi[:,None]-1)
        works=[record['works'][i] for i in record['work_ids'][ids].cpu().tolist()]
        command=record['commands'][future]
        if record['anchors'] is not None:
            previous=torch.cat([record['anchors'][t,None],command[:,:-1]],dim=1)
            command=(command-previous-self.normal['action_mean'])/self.normal['action_scale']
        return record['obs'][history],command,record['completion'][t],works
