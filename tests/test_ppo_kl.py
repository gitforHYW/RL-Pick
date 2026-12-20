"""检验整批 KL 阈值可以提前结束内外两层优化循环。"""
import unittest
import torch
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.rollout_buffer import RolloutBatch
from rlpick.ppo.update import PPOConfig, update_ppo


class KLTests(unittest.TestCase):
    def run_update(self, limit):
        torch.manual_seed(17)
        net = ActorCritic(4, 2)
        x = torch.randn(32, 4)
        _, raw, logp, _ = net.sample_action(x)
        batch = RolloutBatch(x, raw, logp, torch.randn(32), torch.randn(32))
        opt = torch.optim.Adam(net.parameters(), lr=.001)
        return update_ppo(net, opt, batch, PPOConfig(minibatch_size=8, target_kl=limit))

    def test_stop(self):
        result = self.run_update(1e-8)
        self.assertTrue(result["kl_early_stop"])
        self.assertEqual(result["optimizer_steps"], 1)
        self.assertGreater(result["final_kl"], 0.)

    def test_full(self):
        result = self.run_update(100.)
        self.assertFalse(result["kl_early_stop"])
        self.assertEqual(result["optimizer_steps"], 16)
        self.assertNotIn("final_kl", self.run_update(0.))
