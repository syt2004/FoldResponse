import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from fold_env.policy_rng_checkpoint import read_rng_checkpoint, write_rng_checkpoint, snapshot_actor_rng


class PolicyRngCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.identity=dict(work='girl',next_operation=3,native_frame=17676,
                           policy_sha256='a'*64,source_seed=123)
        self.generator=torch.Generator().manual_seed(123)
        torch.randn((4,32,76),generator=self.generator)

    def test_read_only_snapshot_and_roundtrip_preserve_next_random_draw(self):
        actor=SimpleNamespace(generator=self.generator,last_goal=np.arange(7),tick=319)
        before=self.generator.get_state().clone()
        snapshot=snapshot_actor_rng(actor)
        self.assertTrue(torch.equal(before,self.generator.get_state()))
        self.assertEqual(actor.tick,319)
        snapshot['last_goal'][0]=-1
        self.assertEqual(actor.last_goal[0],0)
        with TemporaryDirectory() as directory:
            p=Path(directory)/'actor_rng.npy'
            write_rng_checkpoint(p,snapshot['rng_state'],dict(self.identity,goal_reset_expected=True))
            restored,_=read_rng_checkpoint(p,self.identity)
            other=torch.Generator();other.set_state(torch.as_tensor(restored))
            self.assertTrue(torch.equal(torch.randn((4,32,76),generator=self.generator),
                                        torch.randn((4,32,76),generator=other)))

    def test_reject_different_boundary_policy_seed_and_modified_state(self):
        with TemporaryDirectory() as directory:
            p=Path(directory)/'actor_rng.npy'
            write_rng_checkpoint(p,self.generator.get_state().numpy(),dict(self.identity,goal_reset_expected=True))
            for key in self.identity:
                changed={**self.identity,key:'wrong'}
                with self.assertRaisesRegex(ValueError,'boundary differs'):
                    read_rng_checkpoint(p,changed)
            state=np.load(p);state[-1]^=1;np.save(p,state)
            with self.assertRaisesRegex(ValueError,'modified'):
                read_rng_checkpoint(p,self.identity)

    def test_reject_non_reset_boundary_or_wrong_dtype(self):
        with TemporaryDirectory() as directory:
            p=Path(directory)/'actor_rng.npy'
            with self.assertRaisesRegex(ValueError,'goal-reset'):
                write_rng_checkpoint(p,self.generator.get_state().numpy(),self.identity)
            with self.assertRaisesRegex(ValueError,'uint8'):
                write_rng_checkpoint(p,np.ones(20),dict(self.identity,goal_reset_expected=True))


if __name__=='__main__':unittest.main()
