"""无需启动 Isaac Sim，验证 V18 的噪声、复位和 PPO 条件概率。"""

import unittest

import torch

from rlpick.ppo.actor_critic import ActorCritic, xyz_history
from rlpick.ppo.rollout_buffer import RolloutBuffer, Transition


class ExplorationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = ActorCritic(80, 15, xyz_rho=.95)

    def test_noise_and_partial_reset(self):
        # 固定观测，只测随机量本身。对比相邻两帧每个动作轴的样本相关系数。
        obs = torch.zeros(4096, 80)
        _, first, _, _ = self.model.sample_action(obs, xyz_history(obs))
        done = torch.zeros(len(obs), dtype=torch.bool)
        done[2048:] = True
        history = xyz_history(obs, first, done)
        _, second, _, _ = self.model.sample_action(obs, history)
        corr = torch.corrcoef(torch.cat((first, second), 1).T).diagonal(15)
        # 一半环境复位，其相关性为零，所以全体平均应接近 0.95 / 2。
        torch.testing.assert_close(corr[:3], torch.full((3,), .475), atol=.07, rtol=0)
        self.assertLess(corr[3:].abs().max().item(), .09)
        self.assertFalse(history[2048:].any())
        # 复位行应立即恢复完整方差，连续行只需补充独立的新噪声。
        dist, _ = self.model._distribution(obs, history)
        std = self.model.log_std.exp()
        torch.testing.assert_close(dist.scale[-1], std)
        torch.testing.assert_close(dist.scale[0, :3], std[:3] * (1 - .95**2)**.5)

    def test_shuffled_log_probability(self):
        # 一批内混合完整回合、局部复位和跨帧历史。更新前概率比应为 1。
        buf = RolloutBuffer()
        obs = torch.randn(8, 80)
        history = xyz_history(obs)
        for _ in range(5):
            _, raw, old_log, value = self.model.sample_action(obs, history)
            reset = torch.rand(8) < .25
            buf.add(Transition(obs, raw, old_log, value, torch.zeros(8), value,
                               torch.zeros_like(reset), reset, history))
            history = xyz_history(obs, raw, reset)
            obs = torch.randn_like(obs)
        batch = buf.make_batch(.99, .95, torch.device("cpu"))
        ids = torch.randperm(40)
        new_log, _ = self.model.evaluate_actions(
            batch.observations[ids], batch.raw_actions[ids], batch.histories[ids])
        torch.testing.assert_close(new_log, batch.old_log_probs[ids], atol=1e-5, rtol=1e-5)

    def test_recompute_previous_mean(self):
        # 若新 Actor 的均值偏置增加 1，连续帧条件均值只增加 1-rho，首帧增加 1。
        obs = torch.randn(2, 80)
        history = xyz_history(obs, torch.randn(2, 15), torch.tensor([False, True]))
        before, _ = self.model._distribution(obs, history)
        with torch.no_grad():
            self.model.actor[-1].bias[:3].add_(1.)
        after, _ = self.model._distribution(obs, history)
        torch.testing.assert_close(after.loc[:, 0] - before.loc[:, 0], torch.tensor([.05, 1.]))

    def test_mean_penalty_direction(self):
        # 正负越界都要向零拉回，区间内和边界上的均值不受干预。
        from rlpick.ppo.update import mean_excess_loss
        mean = torch.tensor([[-2., -1.5, .3, 1.5, 2.5]], requires_grad=True)
        loss = mean_excess_loss(mean, 1.5)
        self.assertAlmostEqual(loss.item(), 1.25)
        loss.backward()
        torch.testing.assert_close(mean.grad, torch.tensor([[-1., 0., 0., 0., 2.]]))

    def test_policy_and_noise_saturation_are_separate(self):
        # 构造仅策略 X 轴饱和、实际采样仅 Y 轴半数饱和的一批数据。
        from rlpick.ppo.rollout_buffer import RolloutBatch
        from rlpick.ppo.update import saturation_metrics
        with torch.no_grad():
            self.model.actor[-1].weight.zero_()
            self.model.actor[-1].bias.zero_()
            self.model.actor[-1].bias[0] = -2.
        raw = torch.zeros(2, 15)
        raw[0, 1] = 2.
        batch = RolloutBatch(torch.zeros(2, 80), raw, torch.zeros(2), torch.zeros(2), torch.zeros(2))
        rates = saturation_metrics(self.model, batch)
        self.assertEqual(rates["xyz_saturation_rate"], [1., 0., 0.])
        self.assertEqual(rates["sampled_xyz_saturation_rate"], [0., .5, 0.])
