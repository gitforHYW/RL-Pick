"""不启动 Isaac Sim，单独检查 V20 逆运动学的边界、方向和最优性。"""

import unittest

import torch

from rlpick.sim.constrained_ik import bounded_ik, joint_bounds


class ConstrainedIKTests(unittest.TestCase):
    def test_v19_step_25(self):
        # V19 第 125 轮标准起点第 25 步的实测快照。后三行已经乘以旋转权重 0.2。
        j = torch.tensor([[
            [.084861, .191319, -.079881, .035532, -.110483, .007359],
            [.391797, -.059169, .024703, .121533, .064426, .019623],
            [0., -.399379, -.373727, .034630, -.121284, .007345],
            [0., .059091, .059091, .190765, .054624, .160543],
            [0., .191071, .191071, -.058997, .186035, -.015968],
            [.2, -.000001, -.000001, .011314, .049062, -.118198],
        ]])
        current = torch.tensor([[-.299927, 1.525015, -1.494411, .248252, .713966, 2.063373]])
        goal = torch.tensor([[-.329952, 1.596166, -1.576682, .264326, .796125, 2.080102]])
        error = torch.tensor([[.005742, -.004613, .006361, .018576, .022608, -.004333]])
        error[:, 3:] *= .2
        lo = torch.tensor([[-2.618, 0., -2.967, -1.745, -1.22, -2.0944]])
        hi = torch.tensor([[2.168, 3.14, 0., 1.745, 1.22, 2.0944]])
        damping = torch.eye(6) * .03**2
        # 旧算法的逐轴裁剪把向上 6.36 mm 的指令变成向下约 4.87 mm。
        jt = j.transpose(1, 2)
        delta = (jt @ torch.linalg.solve(j @ jt + damping, error.unsqueeze(-1))).squeeze(-1)
        old = (goal + delta).clamp(current - .12, current + .12).clamp(lo, hi)
        new = bounded_ik(j, error, damping, current, goal, lo, hi)
        self.assertLess((j[:, 2] * (old - goal)).sum().item(), -.004)
        self.assertGreater((j[:, 2] * (new - goal)).sum().item(), .003)

    def test_incompatible_tracking_bounds(self):
        # 外力将关节推到限位外，安全目标仍遵守机械限位和最大步长。
        goal = torch.tensor([[.99, -.99, 0.]])
        lo, hi = joint_bounds(torch.tensor([[1.3, -1.3, .5]]), goal, goal*0-1, goal*0+1)
        torch.testing.assert_close(lo, torch.tensor([[1., -1., .12]]))
        torch.testing.assert_close(hi, lo)

    def test_batched_optimality(self):
        # 包含重复列的奇异矩阵、接近限位、零指令和不同环境的独立限制。
        gen = torch.Generator().manual_seed(43)
        j = torch.randn(256, 6, 6, generator=gen) * .2
        j[::2, :, 4] = j[::2, :, 1]
        error = torch.rand(256, 6, generator=gen) * .016 - .008
        error[0] = 0.
        goal = torch.rand(256, 6, generator=gen) * 2 - 1
        goal[:, ::2] = goal[:, ::2].sign() * .999
        current = goal + torch.rand(256, 6, generator=gen) * .24 - .12
        upper = torch.ones_like(goal)
        lo, hi = joint_bounds(current, goal, -upper, upper)
        result = bounded_ik(j, error, torch.eye(6)*.03**2, current, goal, -upper, upper)
        self.assertTrue(((result >= lo) & (result <= hi)).all())
        torch.testing.assert_close(result[0], goal[0])
        # 凸二次目标的最优解沿负梯度走一步、投影回可行区间后不变。
        delta = result - goal
        residual = (j @ delta.unsqueeze(-1)).squeeze(-1) - error
        grad = (j.transpose(1, 2) @ residual.unsqueeze(-1)).squeeze(-1) + .03**2 * delta
        torch.testing.assert_close((result - grad).clamp(lo, hi), result, atol=2e-6, rtol=0.)
