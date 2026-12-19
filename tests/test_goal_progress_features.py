import numpy as np
import torch
from fold_env.goal_progress_features import goal_progress_features, FEATURE_WIDTH
from fold_env.tasks import FoldGoal


def fixture(operation='fold'):
    rng=np.random.default_rng(24)
    target=rng.normal(size=(20,3))*.06
    target[:,1]=0
    moving=np.arange(20)<10;fixed=~moving
    goal=FoldGoal('test',operation,np.array([[0.,0.],[1.,0.]]),moving,fixed,
        np.zeros(20),target,np.zeros(3),np.eye(3),np.pi)
    return rng,goal


def test_progress_matches_goal_measure_and_does_not_align_moving_panel():
    rng,g=fixture()
    from scipy.spatial.transform import Rotation
    r=Rotation.from_rotvec([.2,.1,-.3]).as_matrix()
    p=g.target_positions@r+np.array([.012,.023,.001])
    p[g.moving]+=[.01,.02,0]
    v=rng.normal(size=p.shape)*.003
    paper=torch.tensor(np.c_[p,v,np.zeros((20,2))],dtype=torch.float64)[None]
    goal=torch.tensor(g.encode(),dtype=torch.float64)[None]
    f=goal_progress_features(paper,goal)[0].numpy()
    expected=g.measure(p,v)
    assert f.shape==(FEATURE_WIDTH,)
    np.testing.assert_allclose(f[6]*.05,expected['moving_error_m'],atol=1e-8)
    np.testing.assert_allclose(f[18]*.05,expected['fixed_error_m'],atol=1e-8)
    assert f[6]*.05>.02
    assert f[18]*.05<1e-7


def test_flip_cannot_remove_goal_orientation_and_empty_panel_is_finite():
    _,g=fixture('flip')
    from scipy.spatial.transform import Rotation
    p=g.target_positions@Rotation.from_rotvec([0,0,1]).as_matrix()
    paper=torch.tensor(np.c_[p,np.zeros((20,5))],dtype=torch.float64)[None]
    goal=torch.tensor(g.encode(),dtype=torch.float64)[None]
    f=goal_progress_features(paper,goal)
    assert f[0,6]*.05>.02
    assert torch.equal(f[0,27:36],torch.zeros(9,dtype=f.dtype))
    goal[:,8+20:8+40]=0
    f=goal_progress_features(paper,goal)
    assert torch.isfinite(f).all() and f.shape==(1,38)
    assert torch.equal(f[0,12:24],torch.zeros(12,dtype=f.dtype))


def test_progress_supports_histories_and_ignores_crease_memory():
    _,g=fixture()
    paper=torch.zeros(3,5,20,8)
    paper[...,:3]=torch.tensor(g.target_positions,dtype=torch.float32)
    goal=torch.tensor(g.encode())[None,None].expand(3,5,-1)
    before=goal_progress_features(paper,goal)
    paper[...,6:]=77
    after=goal_progress_features(paper,goal)
    assert before.shape==(3,5,38) and torch.isfinite(before).all()
    torch.testing.assert_close(before,after,rtol=0,atol=0)


def test_append_progress_preserves_predictions_and_all_existing_adam_states():
    import copy
    from fold_env.shared_diffusion import SharedDiffusion
    from fold_env.progress_conditioning_migration import add_progress_conditioning
    torch.set_num_threads(1)
    c=dict(observation_steps=3,prediction_steps=16,encoder_width=8,condition_width=16,
        unet_dims=[16,32],control_stride=20,diffusion_train_steps=100,diffusion_inference_steps=4,
        prediction_type='sample',action_representation='absolute',completion_weight=.01)
    shapes={'paper':160,'goal':128}
    old=SharedDiffusion(c,shapes).eval();optimizer=torch.optim.AdamW(old.parameters())
    for p in old.parameters():p.grad=torch.ones_like(p)
    optimizer.step()
    saved=dict(config=c,shapes=shapes,step=300,model=copy.deepcopy(old.state_dict()),
        ema=copy.deepcopy(old.state_dict()),optimizer=copy.deepcopy(optimizer.state_dict()))
    updated=dict(c,goal_progress_conditioning=dict(version='fixed_panel_progress_v1',
        position_scale_m=.05,velocity_scale_m_s=.05,hidden_width=8))
    rng=torch.get_rng_state().clone()
    migrated=add_progress_conditioning(saved,updated)
    torch.testing.assert_close(rng,torch.get_rng_state(),rtol=0,atol=0)
    new=SharedDiffusion(updated,shapes).eval();new.load_state_dict(migrated['model'])
    new.set_observation_statistics(dict(obs_mean=np.zeros(288),obs_std=np.ones(288)))
    _,g=fixture();obs=torch.randn(2,3,288)*.01
    obs[...,:128]=torch.tensor(g.encode())
    obs[...,128:].reshape(2,3,20,8)[...,:3]=torch.tensor(g.target_positions,dtype=torch.float32)
    torch.testing.assert_close(old.condition(obs),new.condition(obs),rtol=0,atol=0)
    a,_=old.predict(obs,torch.Generator().manual_seed(9))
    b,_=new.predict(obs,torch.Generator().manual_seed(9))
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    for kind in ('model','ema'):
        for key,value in saved[kind].items():
            torch.testing.assert_close(value,migrated[kind][key],rtol=0,atol=0)
    for index,state in saved['optimizer']['state'].items():
        for key,value in state.items():
            torch.testing.assert_close(value,migrated['optimizer']['state'][index][key],rtol=0,atol=0)
    resumed=torch.optim.AdamW(new.parameters());resumed.load_state_dict(migrated['optimizer'])
    new.train();loss,_=new.loss(obs,torch.randn(2,16,76),torch.zeros(2),torch.ones(76))
    loss.backward();resumed.step()
    assert torch.count_nonzero(new.goal_progress_projection.weight)>0
    # Diagnostic modality ablation must not leak the removed goal through the
    # derived geometry path. Normal training does not enable this ablation.
    new.eval();new.ignored_observation_keys={'goal'}
    changed=obs.clone();changed[...,:128]+=1
    torch.testing.assert_close(new.condition(obs),new.condition(changed),rtol=0,atol=0)
