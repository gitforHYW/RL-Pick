"""无需启动 Isaac Sim 即可检查观测排列、数值尺度和手形控制。"""

import json
import unittest
from pathlib import Path

import torch

from rlpick.envs.policy_io import (
    ANGLE_MINUS, ANGLE_PLUS, JOINT_CHANNELS, finger_angles, joint_observation,
    ACTION_DIM, HAND_CHANNELS, OBS_DIM, absolute_grip, normalized_observation,
    hand_anchors, hand_angles, initial_hand, hand_released,
)
from rlpick.ppo.actor_critic import ActorCritic


class PolicyIOTests(unittest.TestCase):
    def test_absolute_targets(self):
        # 包含旧回放中常见的负动作。目标应当从上下两个方向收敛到同一数值。
        actions = torch.tensor([-1., -.49, 0., .5, 1.])
        for start in (0., 1.):
            grip = torch.full_like(actions, start)
            for _ in range(14):
                updated = absolute_grip(grip, actions)
                self.assertTrue(((updated - grip).abs() <= .080001).all())
                grip = updated
            torch.testing.assert_close(grip, torch.tensor([0., .255, .5, .75, 1.]))

    def test_independent_channels_and_reset(self):
        path = Path(__file__).resolve().parents[1] / "configs/pick_place_top_grasp_waypoints.json"
        cfg = json.loads(path.read_text())["finger_targets_rad"]
        neutral, opened, closed = (torch.tensor(cfg[k]) for k in ("neutral", "opened", "closed"))
        anchors = hand_anchors(neutral, opened, closed)
        channels = torch.tensor(HAND_CHANNELS)
        # 每个环境只改变一个通道。其余手指的目标角度不应变化。
        baseline = torch.full((6, 6), .5)
        before = hand_angles(baseline, channels, anchors)
        after = hand_angles(baseline + .5 * torch.eye(6), channels, anchors)
        expected = [[1, 2, 3], [5, 6, 7], [9, 10, 11], [14, 15], [12, 13], [0]]
        for row, joints in zip(after - before, expected):
            self.assertEqual((row.abs() > 1e-6).nonzero().flatten().tolist(), joints)
        # 原来的自然、预备和抓取姿态均应可达，无名指和中指在捏合时可独立保持张开。
        commands = initial_hand(torch.tensor([0., .5, 1.]), torch.stack([neutral[0], opened[0], closed[0]]))
        commands[2, 1:3] = .5
        torch.testing.assert_close(hand_angles(commands, channels, anchors), torch.stack([neutral, opened, closed]))
        self.assertEqual(hand_released(baseline + .5 * torch.eye(6)).tolist(), [False, True, True, False, True, True])

    def test_nine_channels(self):
        channels = torch.tensor(JOINT_CHANNELS)
        low, high = torch.tensor(ANGLE_MINUS), torch.tensor(ANGLE_PLUS)
        mid = ((low + high) / 2).repeat(9, 1)
        # 九个环境各改变一个动作，查看变化的关节是否独立且不超过单步限速。
        out = finger_angles(torch.eye(9), mid, channels, low, high)
        self.assertLessEqual((out - mid).abs().max().item(), .120001)
        expected = [[1], [2, 3], [5], [6, 7], [9], [10, 11], [14], [15], [12, 13]]
        for delta, group in zip(out - mid, expected):
            self.assertEqual((delta.abs() > 1e-6).nonzero().flatten().tolist(), group)
        for sign, goal in [(-1., low), (1., high)]:
            for _ in range(18):
                out = finger_angles(torch.full((9, 9), sign), out, channels, low, high)
            torch.testing.assert_close(out, goal.expand_as(out))

    def test_joint_observation(self):
        obs = joint_observation(
            arm_q=torch.zeros(3, 6), arm_dq=torch.zeros(3, 6), hand_q=torch.full((3, 16), torch.pi / 2),
            hand_dq=torch.zeros(3, 16), palm_wxyz=torch.ones(3, 4), cube_delta=torch.full((3, 3), -.15),
            cube_wxyz=torch.zeros(3, 4), velocity=torch.zeros(3, 3), clearance=torch.tensor([0., .01, .1]),
            last_action=torch.ones(3, 15), release_delta=torch.zeros(3, 3), phase_code=torch.eye(3).bool(),
        )
        self.assertEqual(obs.shape, (3, 80))
        torch.testing.assert_close(obs[:, 12:28], torch.full((3, 16), .5))
        torch.testing.assert_close(obs[:, 48:51], torch.full((3, 3), -.5))
        torch.testing.assert_close(obs[:, 58], torch.tensor([0., .1, 1.]))
        torch.testing.assert_close(obs[:, 59:74], torch.ones(3, 15))
        torch.testing.assert_close(obs[:, 77:], torch.eye(3))
        mean, std, value = ActorCritic(OBS_DIM, ACTION_DIM)(obs[:1])
        self.assertEqual(mean.shape, (1, 15))
        self.assertTrue(all(torch.isfinite(x).all() for x in (mean, std, value)))

    def test_legacy_inputs(self):
        obs = normalized_observation(
            arm_q=torch.full((3, 6), torch.pi / 2), arm_dq=torch.zeros(3, 6),
            palm_wxyz=torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1),
            grip=torch.tensor([0., .5, 1.])[:, None].expand(3, 6), pad_delta=torch.full((3, 6), -.15),
            velocity=torch.zeros(3, 3), clearance=torch.tensor([0., .01, .1]),
            finger_force=torch.zeros(3, 2), table_peak=torch.tensor([0., 5., 1e6]),
            last_action=torch.zeros(3, 12), phase_code=torch.eye(3).bool(),
            release_delta=torch.full((3, 3), .3),
        )
        self.assertEqual(obs.shape, (3, 53))
        torch.testing.assert_close(obs[:, :6], torch.full((3, 6), .5))
        torch.testing.assert_close(obs[:, 22:28], torch.full((3, 6), -.5))
        torch.testing.assert_close(obs[:, 31], torch.tensor([0., .1, 1.]))
        torch.testing.assert_close(obs[:, 34], torch.tensor([0., .761594, 1.]))
        torch.testing.assert_close(obs[:, 47:50], torch.eye(3))
        torch.testing.assert_close(obs[:, 50:], torch.ones(3, 3))
        # 验证单环境推理也保留批次维。
        mean, std, value = ActorCritic(53, 12)(obs[:1])
        self.assertEqual(mean.shape, (1, 12))
        self.assertEqual(value.shape, (1,))
        self.assertTrue(all(torch.isfinite(x).all() for x in (mean, std, value)))
