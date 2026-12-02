"""Focused tests for new coordinate-search branch; no CADICA images needed."""
import unittest

import numpy as np
import torch
from PIL import Image
from cadica.reward import iou_matrix

from .core import (ABSTAIN, TRIGGER, BoxSearchEnv, NStepBuffer,
                   PrioritizedReplay, RainbowBoxNet, behavior_clone_update,
                   c51_projection, curriculum_start_box, mask_q_values,
                   rainbow_update)
from .run import evaluate_start_boxes
from .hybrid_ppo import apply_continuous_action, expert_residual_action


class CoordinateRLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_environment_geometry_and_unknown_action(self):
        image = Image.new("L", (100, 100), 128)
        env = BoxSearchEnv(image, [[30, 30, 60, 60]], max_steps=4)
        pixels, geometry = env.reset()
        self.assertEqual(pixels.shape, (2, 64, 64))
        self.assertEqual(geometry.shape, (5,))
        _, _, done = env.step(0)
        self.assertFalse(done)
        self.assertTrue(((env.box >= 0) & (env.box <= 1)).all())
        _, reward, done = env.step(TRIGGER)
        self.assertTrue(done)
        self.assertIsNotNone(env.prediction_pixels())
        self.assertTrue(np.isfinite(reward))
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_gt_is_reward_only_and_negative_can_abstain(self):
        image = Image.new("L", (100, 100), 128)
        positive = BoxSearchEnv(image, [[30, 30, 60, 60]])
        negative = BoxSearchEnv(image, [])
        a = positive.observe(); b = negative.observe()
        self.assertTrue(np.array_equal(a[0], b[0]))
        self.assertTrue(np.array_equal(a[1], b[1]))
        self.assertLess(positive.step(ABSTAIN)[1], 0)
        self.assertGreater(negative.step(ABSTAIN)[1], 0)

    def test_positive_only_timeout_emits_box(self):
        image = Image.new("L", (100, 100), 128)
        env = BoxSearchEnv(image, [[30, 30, 60, 60]], max_steps=1,
                           force_trigger_on_timeout=True)
        _, reward, done = env.step(0)
        self.assertTrue(done)
        self.assertIsNotNone(env.prediction_pixels())
        self.assertTrue(np.isfinite(reward))

    def test_terminal_action_mask_and_shaped_reward(self):
        env = BoxSearchEnv(Image.new("L", (100, 100), 128), [[30, 30, 60, 60]],
                           max_steps=5, min_trigger_steps=2,
                           reward_profile="shaped")
        self.assertNotIn(TRIGGER, env.allowed_actions(10))
        with self.assertRaises(ValueError):
            env.step(TRIGGER)
        geometry = torch.from_numpy(env.observe()[1][None])
        q = mask_q_values(torch.zeros((1, 10)), geometry, 5, 2)
        self.assertTrue(torch.isneginf(q[0, TRIGGER]))
        env.step(0)
        env.step(0)
        self.assertIn(TRIGGER, env.allowed_actions(10))
        self.assertTrue(np.isfinite(env.step(TRIGGER)[1]))

    def test_rgb_multiscale_observation(self):
        image = Image.new("RGB", (100, 100), (120, 20, 20))
        env = BoxSearchEnv(image, [[30, 30, 60, 60]], image_mode="RGB",
                           observation_size=96)
        pixels, geometry = env.reset()
        self.assertEqual(pixels.shape, (6, 96, 96))
        self.assertEqual(geometry.shape, (5,))
        model = RainbowBoxNet(in_channels=6)
        self.assertEqual(tuple(model.q_values(torch.from_numpy(pixels[None]),
                                              torch.from_numpy(geometry[None])).shape),
                         (1, 11))

    def test_n_step_terminal_flush_and_projection(self):
        obs = (np.zeros((2, 64, 64), dtype=np.uint8), np.zeros(5, dtype=np.float32))
        buffer = NStepBuffer(n=3, gamma=.9)
        self.assertEqual(buffer.push(obs, 0, 1, obs, False), [])
        transitions = buffer.push(obs, 1, 2, obs, True)
        self.assertEqual(len(transitions), 2)
        self.assertAlmostEqual(transitions[0].reward, 2.8)
        self.assertTrue(all(t.done for t in transitions))
        support = torch.linspace(-2, 2, 5)
        probabilities = torch.full((2, 5), .2)
        out = c51_projection(probabilities, torch.tensor([1., 0.]),
                             torch.ones(2), torch.tensor([True, False]), support)
        self.assertTrue(torch.allclose(out.sum(1), torch.ones(2), atol=1e-5))
        self.assertAlmostEqual(float(out[0, 3]), 1.0, places=5)

    def test_rainbow_update_is_finite(self):
        torch.manual_seed(4)
        online, target = RainbowBoxNet(), RainbowBoxNet()
        target.load_state_dict(online.state_dict())
        optimizer = torch.optim.Adam(online.parameters(), lr=1e-4)
        replay = PrioritizedReplay(capacity=8)
        demos = PrioritizedReplay(capacity=8)
        from .core import Transition
        for i in range(4):
            obs = (np.full((2, 64, 64), i * 30, dtype=np.uint8), np.zeros(5, dtype=np.float32))
            replay.add(Transition(obs, i, float(i) / 4, obs, True, .9))
            demos.add(Transition(obs, i, float(i) / 4, obs, True, .9, demo=True))
        loss = rainbow_update(online, target, optimizer, replay, 4, "cpu",
                              imitation_weight=0.5, demo_replay=demos,
                              demo_fraction=0.5, min_trigger_steps=2)
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(np.isfinite(replay.priority[:4]).all())
        self.assertTrue(np.isfinite(demos.priority[:4]).all())

    def test_behavior_cloning_and_curriculum_are_valid(self):
        import random
        from .core import Transition
        env = BoxSearchEnv(Image.new("L", (100, 100), 128), [[40, 40, 55, 55]])
        start = curriculum_start_box(env, random.Random(7), progress=0.0)
        self.assertTrue(((start >= 0) & (start <= 1)).all())
        self.assertTrue((start[2:] > start[:2]).all())
        self.assertTrue(np.array_equal(
            curriculum_start_box(env, random.Random(7), progress=1.0),
            env.initial_box))
        model = RainbowBoxNet()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        demos = PrioritizedReplay(capacity=8)
        obs = env.reset()
        for action in range(4):
            demos.add(Transition(obs, action, 0.0, obs, True, .99, demo=True))
        loss = behavior_clone_update(model, optimizer, demos, 4, "cpu")
        self.assertTrue(np.isfinite(loss))

    def test_hybrid_proposal_baseline(self):
        frame = {"path": "x.png", "width": 100, "height": 100,
                 "boxes": [{"xyxy": [20, 20, 60, 60]}]}
        stats = evaluate_start_boxes(
            [("p1", frame)], {"x.png": np.asarray([.2, .2, .6, .6], dtype=np.float32)})
        self.assertEqual(stats["tp"], 1)
        self.assertAlmostEqual(stats["mean_positive_iou"], 1.0, places=6)

    def test_continuous_expert_moves_toward_target(self):
        start = np.asarray([.05, .05, .25, .25], dtype=np.float32)
        target = np.asarray([[.45, .45, .70, .70]], dtype=np.float32)
        before = float(iou_matrix([start], target).max())
        action = expert_residual_action(start, target)
        moved = apply_continuous_action(start, action)
        after = float(iou_matrix([moved], target).max())
        self.assertGreater(after, before)
        self.assertTrue(((moved >= 0) & (moved <= 1)).all())


if __name__ == "__main__":
    unittest.main()
