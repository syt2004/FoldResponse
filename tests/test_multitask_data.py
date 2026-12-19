import copy
import unittest
import numpy as np
from fold_env.multitask_data import augment_observation, handoff_condition, pattern_feature, physics_contract, transition_content_digest, encode_paper_history
from fold_env.tasks import FoldGoal


class SharedFoldContractTests(unittest.TestCase):
    def test_crease_wrap_is_continuous_for_the_shared_policy(self):
        raw = np.zeros((2, 14), np.float32)
        raw[0, 6] = np.pi-1e-4
        raw[1, 6] = -np.pi+1e-4
        encoded = encode_paper_history(raw)
        self.assertEqual(encoded.shape, (2, 16))
        self.assertLess(float(np.max(abs(encoded[0]-encoded[1]))), .001)
        self.assertGreater(float(abs(raw[0, 6]-raw[1, 6])), 6.)

    def test_content_fingerprint_ignores_container_and_dict_order(self):
        a = np.array([[1., 2.]], dtype=np.float32)
        self.assertEqual(transition_content_digest({'a': a, 'b': a+1}),
                         transition_content_digest({'b': a+1, 'a': a.copy()}))
        self.assertNotEqual(transition_content_digest({'a': a}), transition_content_digest({'a': a+1}))

    def test_handoff_distinguishes_identical_shape_with_different_release(self):
        self.assertEqual(handoff_condition(0, 1).tolist(), [0, 0, 1, 1, 1])
        self.assertEqual(handoff_condition(0, 3).tolist(), [0, 1, 0, 0, 0])
        self.assertEqual(handoff_condition(1, 3).tolist(), [0, 0, 0, 1, 0])

    def test_pattern_order_and_endpoint_direction_do_not_change_features(self):
        segments = np.array([[[0., 0.], [.1, .1]], [[.1, 0.], [0., .2]]])
        np.testing.assert_array_equal(pattern_feature(segments), pattern_feature(segments[::-1, ::-1]))
        with self.assertRaises(ValueError):
            pattern_feature(np.repeat(segments, 9, axis=0))

    def test_material_geometry_may_vary_but_physics_may_not(self):
        original = dict(dt=.005, grasp_assist=dict(stiffness_npm=5000.,
            scored_paper=dict(segments=[[[0, 0], [0, 1]]], sha256='a', self_contact=False)))
        varied = copy.deepcopy(original)
        varied['grasp_assist']['scored_paper'].update(segments=[[[0, 0], [1, 0]]], sha256='b')
        self.assertEqual(physics_contract(original), physics_contract(varied))
        varied['grasp_assist']['stiffness_npm'] = 9000.
        self.assertNotEqual(physics_contract(original), physics_contract(varied))
        self.assertIn('segments', original['grasp_assist']['scored_paper'])

    def test_online_augmentation_uses_state_and_goal_not_teacher_time(self):
        uv = np.array([[-.1, 0.], [.1, 0.]])
        goal = FoldGoal('fold', 'fold', np.array([[0., -.1], [0., .1]]),
            np.array([False, True]), np.array([True, False]), np.zeros(2),
            np.zeros((2, 3)), np.array([.02, 0., .01]), np.eye(3), np.pi)
        result = augment_observation({'paper': np.zeros(14)}, goal, uv, [goal.crease_uv], handoff_condition(0, 1))
        self.assertNotIn('operation_time', result)
        self.assertNotIn('operation_done', result)
        self.assertNotIn('task_id', result)
        np.testing.assert_array_equal(result['goal_world_frame'].reshape(4, 4)[:3, 3], np.float32(goal.origin))


if __name__ == '__main__':
    unittest.main()
