import numpy as np
from fold_env.diffusion_data import ChunkData
from fold_env.policy_control import bounded_policy_action


def test_relative_labels_preserve_every_horizon_target():
    cache='outputs/datasets/pureland27_dp_cache_v1'
    absolute=ChunkData(cache,3,16)
    relative=ChunkData(cache,3,16,'delta_command')
    x,y,d,w=absolute.sample(np.random.default_rng(729),128)
    rx,ry,rd,rw=relative.sample(np.random.default_rng(729),128)
    np.testing.assert_array_equal(x,rx)
    np.testing.assert_array_equal(d,rd)
    assert w==rw
    anchor=x[:,-1,relative.control_offset:relative.control_offset+76]
    np.testing.assert_allclose(np.cumsum(ry,axis=1)+anchor[:,None],y,atol=3e-7)


def test_bounded_action_keeps_common_coordination_and_speed_limits():
    scale=np.tile(np.r_[np.ones(3),np.full(3,4.),np.full(22,6.)],2)
    limits=dict(wrist_m_s=.4,rotation_rad_s=2.5,joint_rad_s=2.1,smoothing_seconds=.03)
    rng=np.random.default_rng(98);previous=np.zeros(56)
    for _ in range(300):
        raw=rng.normal(size=56)*4
        result=bounded_policy_action(raw,previous,scale,.005,limits)
        velocity=result*scale
        assert np.max(np.abs(result))<=1+1e-10
        for k in (0,28):
            assert np.linalg.norm(velocity[k:k+3])<=.4+1e-10
            assert np.linalg.norm(velocity[k+3:k+6])<=2.5+1e-10
            assert np.max(np.abs(velocity[k+6:k+28]))<=2.1+1e-10
        previous=result
    immediate=bounded_policy_action(raw,np.zeros(56),scale,.005,dict(limits,smoothing_seconds=0))
    ratio=immediate/raw
    np.testing.assert_allclose(ratio,ratio[0])
