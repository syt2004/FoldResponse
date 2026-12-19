import numpy as np
import torch
from fold_env.shared_diffusion import SharedDiffusion
from fold_env.material_response import ResponseWorld,triplets
from fold_env.response_selection import Outcome,options


def make():
    torch.manual_seed(8)
    torch.set_num_threads(1)
    n=8
    shapes=dict(goal=8+6*n,paper=8*n,material_uv=2*n,grasp_assist=4,
                constraint_release=4*n,control_targets=76)
    cfg=dict(encoder_width=8,condition_width=16,observation_steps=5,unet_dims=[16,32],
             diffusion_train_steps=100,diffusion_inference_steps=4,prediction_steps=16,
             prediction_type='sample',completion_weight=.01,wrist_anchor_residual=True,
             material_response={'scale':.5},action_loss_opening_weight=2,action_loss_hand_motion_weight=2)
    m=SharedDiffusion(cfg,shapes)
    width=sum(shapes.values())
    m.set_observation_statistics(dict(obs_mean=np.zeros(width),obs_std=np.ones(width),
        action_mean=np.zeros(76),action_scale=np.ones(76),action_active=np.ones(76)))
    return m,torch.randn(3,5,width)


def test_unverified_suffix_cannot_affect_loss_or_gradient():
    m,x=make()
    y=torch.randn(3,16,76)
    lengths=torch.tensor([2,4,6])
    def compute(label):
        torch.manual_seed(8)
        m.zero_grad(set_to_none=True)
        loss,_=m.loss(x,label,None,torch.ones(76),verified_steps=lengths)
        loss.backward()
        return loss.item(),m.material_projection.weight.grad.clone()
    a=compute(y)
    y[torch.arange(16)[None,:]>=lengths[:,None]]=123
    b=compute(y)
    assert a[0]==b[0] and torch.equal(a[1],b[1]) and a[1].abs().sum()>0
    y[:,0,3]+=1.
    assert compute(y)[0]!=a[0]


def test_no_future_commands_enter_state_or_deployed_policy():
    m,x=make()
    world=ResponseWorld(m.shapes)
    q=torch.randn(3,2,6,76)
    a=world(x,q)
    q[:,:,3:]+=5
    b=world(x,q)
    assert torch.equal(a['z'],b['z'])
    assert torch.equal(a['flow'][:,:,:3],b['flow'][:,:,:3])
    assert not torch.equal(a['flow'],b['flow'])
    assert all(not isinstance(t,ResponseWorld) for t in m.modules())
    m.eval()
    cond=m.condition(x)
    m.material_ablation='off'
    assert not torch.equal(cond,m.condition(x))
    m.ignored_observation_keys={'goal'}
    m.material_ablation=None
    y=x.clone()
    y[...,m.material_encoder.layout['goal']]=0
    torch.testing.assert_close(m.condition(x),m.condition(y))


def test_comparisons_need_different_works_and_non_ties():
    distance=torch.tensor([[0.,.01,.15,1.],[.01,0.,.2,1.],[.15,.2,0.,.2],[1.,1.,.2,0.]])
    ids=triplets(distance,torch.ones_like(distance,dtype=torch.bool),torch.tensor([0,0,1,2]))
    assert ids.tolist()==[[0,2,3],[1,2,3],[3,2,0]]
    d=torch.tensor([[0.,.01,.6,1.],[.01,0.,.2,1.],[.6,.2,0.,.2],[1.,1.,.2,0.]])
    hard=triplets(d,torch.ones_like(d,dtype=torch.bool),torch.arange(4),
                  torch.tensor([[0.],[1.],[.01],[2.]]))
    assert hard[0].tolist()==[0,1,2]


def test_simulation_and_world_score_same_units():
    m,x=make()
    x=x[0].numpy()
    layout=m.material_encoder.layout
    x[-1,layout['goal']][8:24]=np.r_[np.ones(4),np.zeros(8),np.ones(4)]
    outcome=Outcome(x,layout)
    names,c=options(np.zeros((3,6,76),'f'),outcome.current,
        {'joint_indices':[1,2],'closed_joint_radians':{'right':[1,1]}},False)
    assert len(names)==len(c) and not c[0].any()
    grip=np.zeros((len(c),6,2))
    grip[1,:,1]=1
    points=np.tile(outcome.xyz,(len(c),6,1,1))
    scores=outcome.score(points,grip,c)
    assert scores.argmax()==1
    for i in range(len(c)):
        assert scores[i]==outcome.score(points[i],grip[i],c[i])


def test_local_response_calibration_fits_without_candidate_ids():
    from fold_env.response_calibration import calibrated_scores,features,fit
    from types import SimpleNamespace
    state=SimpleNamespace(current=np.zeros(76),start=.2,held=True,release=False)
    cmds=np.zeros((4,6,76))
    cmds[1:,-1,41]=[-.01,.01,.02]
    scores=np.array([0.,-.5,.5,1.])
    x=features(state,cmds,scores)
    data=[(name,x,-scores) for name in ['one','two','three']]
    calibration=fit(data)
    result=calibrated_scores(state,cmds,scores,calibration)
    assert result.argmax()==1
    perm=[0,3,1,2]
    np.testing.assert_allclose(result[perm],calibrated_scores(state,cmds[perm],scores[perm],calibration))
    state.release=True
    np.testing.assert_array_equal(calibrated_scores(state,cmds,scores,calibration),scores)
