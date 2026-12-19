import copy
from collections import deque
import numpy as np
import torch
from fold_env.diffusion_data import ChunkData,DeviceChunkData
from fold_env.observation_history import observation_offsets,extend_history_checkpoint
from fold_env.shared_diffusion import SharedDiffusion,DiffusionActor


def test_sparse_histories_match_online_ticks_and_stop_at_goal_boundaries():
    torch.set_num_threads(1)
    offsets=(-20,-10,-2,-1,0)
    data=ChunkData.__new__(ChunkData);data.index={'shapes':{'control_targets':76}}
    data.observation_steps=5;data.history_offsets=offsets;data.horizon=16;data.action_representation='absolute'
    data.start_sampling_probability=0.;data.records=[];data.groups={'train':{'work':[0]},'valid':{'work':[1]}}
    for split in ('train','valid'):
        values=np.repeat(np.arange(100,dtype=np.float32)[:,None],76,axis=1)
        data.records.append(dict(split=split,task='work',rows=100,boundaries=[[0,50],[50,100]],
                                 observations=values,commands=values,completion=np.zeros(100,np.float32)))
    stats=dict(obs_mean=np.zeros(76,np.float32),obs_std=np.ones(76,np.float32)*100,
               action_mean=np.zeros(76,np.float32),action_scale=np.ones(76,np.float32))
    fast=DeviceChunkData(data,stats,'cpu')
    for device in (False,True):
        if device:
            torch.manual_seed(13);x,y,_,_=fast.sample(300,'train');x=np.asarray(x)*100;y=np.asarray(y)
        else:x,y,_,_=data.sample(np.random.default_rng(13),300,'train')
        t=y[:,0,0];lo=(t//50)*50
        expected=np.maximum(t[:,None]+np.asarray(offsets),lo[:,None])
        np.testing.assert_allclose(x[...,0],expected,atol=1e-5)
    queue=deque([0]*21,maxlen=21)
    for tick in range(50):
        if tick:queue.append(tick)
        actual=np.asarray(queue)[np.asarray(offsets)-1]
        np.testing.assert_array_equal(actual,np.maximum(tick+np.asarray(offsets),0))


def test_history_migration_preserves_predictions_and_adam_state():
    torch.set_num_threads(1)
    config=dict(observation_steps=3,prediction_steps=16,encoder_width=8,condition_width=16,
        unet_dims=[16,32],control_stride=20,diffusion_train_steps=100,diffusion_inference_steps=4,
        prediction_type='sample',action_representation='absolute',completion_weight=.01)
    old=SharedDiffusion(config,{'state':4}).eval();optimizer=torch.optim.AdamW(old.parameters())
    for parameter in old.parameters():parameter.grad=torch.ones_like(parameter)
    optimizer.step()
    saved=dict(config=config,shapes={'state':4},model=copy.deepcopy(old.state_dict()),
        ema=copy.deepcopy(old.state_dict()),optimizer=copy.deepcopy(optimizer.state_dict()),step=250)
    updated=dict(config,observation_steps=5,observation_offsets=[-20,-10,-2,-1,0])
    expanded=extend_history_checkpoint(saved,updated)
    new=SharedDiffusion(updated,saved['shapes']).eval();new.load_state_dict(expanded['model'])
    recent=torch.randn(2,3,4);history=torch.cat([torch.randn(2,2,4),recent],1)
    torch.testing.assert_close(old.condition(recent),new.condition(history),atol=2e-6,rtol=2e-6)
    before,_=old.predict(recent,torch.Generator().manual_seed(17))
    after,_=new.predict(history,torch.Generator().manual_seed(17))
    torch.testing.assert_close(before,after,atol=1e-5,rtol=1e-5)
    key='fusion.0.weight';width=saved['model'][key].shape[1]
    for kind in ('model','ema'):
        for name,value in saved[kind].items():
            actual=expanded[kind][name]
            if name==key:
                assert torch.count_nonzero(actual[:,:-width])==0;actual=actual[:,-width:]
            torch.testing.assert_close(value,actual,rtol=0,atol=0)
    names=[n for n,_ in old.named_parameters()];index=names.index(key)
    for i,state in saved['optimizer']['state'].items():
        for name,value in state.items():
            actual=expanded['optimizer']['state'][i][name]
            if i==index and name in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
                assert torch.count_nonzero(actual[:,:-width])==0;actual=actual[:,-width:]
            torch.testing.assert_close(value,actual,rtol=0,atol=0)
    resumed=torch.optim.AdamW(new.parameters());resumed.load_state_dict(expanded['optimizer'])
    for parameter in new.parameters():parameter.grad=torch.ones_like(parameter)
    resumed.step() # catches incorrectly shaped migrated optimizer moments


def test_history_offsets_reject_future_or_reordered_recent_inputs():
    for values in ([0,1,2],[-1,-2,0],[-1,-1,0]):
        try:observation_offsets(3,values)
        except ValueError:pass
        else:raise AssertionError('Invalid history accepted')


def test_actual_actor_uses_sparse_history_and_resets_at_new_goal():
    actor=DiffusionActor.__new__(DiffusionActor)
    actor.config=dict(observation_steps=5,observation_offsets=[-20,-10,-2,-1,0],
                      control_stride=1,execute_steps=1,prediction_steps=4,action_representation='absolute')
    actor.device='cpu';actor.generator=torch.Generator().manual_seed(4)
    actor.held_execution=None;actor.free_execution=None
    identity=np.r_[np.eye(4).ravel(),np.zeros(22),np.eye(4).ravel(),np.zeros(22)].astype(np.float32)
    actor.stats=dict(obs_mean=np.zeros(77,np.float32),obs_std=np.ones(77,np.float32),
                     action_mean=identity,action_scale=np.ones(76,np.float32),action_active=np.ones(76,np.float32))
    actor.saved=dict(shapes={'control_targets':76,'goal':1},
                     control_contract=dict(dt=.1,action_scale=np.ones(56)))
    class Capture:
        def predict(self,obs,*args,**kwargs):
            self.input=obs.clone();return torch.zeros(1,4,76),torch.zeros(1)
    actor.model=Capture();actor.reset();start=0
    for tick in range(40):
        if tick==25:start=25
        command=identity.copy();command[3]=tick/100
        obs=dict(control_targets=command,goal=np.array([float(start)],np.float32),
                 goal_world_frame=np.eye(4,dtype=np.float32).ravel())
        action,_=actor.act(obs)
        assert np.isfinite(action).all()
        expected=np.maximum(tick+np.array(actor.config['observation_offsets']),start)/100
        np.testing.assert_allclose(actor.model.input[0,:,3].numpy(),expected,atol=1e-7)
