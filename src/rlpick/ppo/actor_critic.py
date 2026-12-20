"""PPO 的策略网络 Actor 和价值网络 Critic。"""

import math

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


def _squashed_log_prob(dist: Normal, raw_action: torch.Tensor) -> torch.Tensor:
    # 正态分布产生 raw_action，环境接收 tanh(raw_action)。变量变换会改变概率密度，
    # 因此需要减去 log(1 - tanh(raw_action)^2)。softplus 的写法在动作很大时也能保持数值稳定。
    log_det = 2.0 * (math.log(2.0) - raw_action - F.softplus(-2.0 * raw_action))
    # 各动作分量独立，联合概率相乘，在对数空间就变成求和。结果每条观测只剩一个数。
    return (dist.log_prob(raw_action) - log_det).sum(dim=-1)


def xyz_history(obs, raw_action=None, done=None):
    """为每个环境保存上一帧的观测、未压缩的 XYZ 动作、历史有效标志。"""
    # 共 obs_dim + 4 列。首次启动或整批切换课程时，每行都从独立噪声开始。
    if raw_action is None:
        return obs.new_zeros((len(obs), obs.shape[-1] + 4))
    # cat 生成新的张量，旧记录即使跨过 PPO 更新也不会被原地改写。
    # done 包含真正终止和超时，任一发生时只清空该环境的行。
    history = torch.cat((obs, raw_action[:, :3], torch.ones_like(obs[:, :1])), dim=1)
    return history.masked_fill(done[:, None], 0.)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, *, xyz_rho: float = 0.) -> None:
        super().__init__()
        if not 0 <= xyz_rho < 1 or (xyz_rho and act_dim < 3):
            raise ValueError("XYZ 相关系数需在 [0, 1) 内，启用时至少需要三维动作。")
        self.xyz_rho = xyz_rho
        # 两个网络读同一份观测。Actor 为每个动作轴输出均值，Critic 为整条观测输出一个状态价值。
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        # Parameter 让 Adam 能学习每个动作轴的探索尺度。取 exp() 后标准差为正。
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def forward(self, obs: torch.Tensor):
        mean = self.actor(obs)
        std = self.log_std.exp().expand_as(mean)
        # 只去掉 Critic 末尾那一维，保留批大小为 1 的情况。
        value = self.critic(obs).squeeze(-1)
        return mean, std, value

    def _distribution(self, obs, history):
        """采样和更新共用同一条件分布。Actor、Critic 的输入维度保持不变。"""
        mean, std, value = self(obs)
        if self.xyz_rho:
            if history is None:
                raise ValueError("时间相关探索需要提供 xyz_history，首帧也需提供零历史。")
            # 只对世界坐标 XYZ 加入相关性。回合第一帧有效标志为零，恢复完整标准差。
            rho = self.xyz_rho * history[:, -1:]
            # PPO 更新后均值会变，必须用当前 Actor 重算上一帧均值并允许梯度通过。
            # 每个轴的标准差与状态无关，因此上一帧标准化噪声乘回当前标准差时恰好约掉。
            previous_mean = self.actor(history[:, :-4])[:, :3]
            residual = history[:, -4:-1] - previous_mean
            xyz_mean = mean[:, :3] + rho * residual
            # 新的独立噪声只占 sqrt(1-rho²)，使固定策略下噪声的边际方差不变。
            xyz_std = std[:, :3] * torch.sqrt(1. - rho.square())
            mean = torch.cat((xyz_mean, mean[:, 3:]), dim=1)
            std = torch.cat((xyz_std, std[:, 3:]), dim=1)
        return Normal(mean, std), value

    @torch.no_grad()
    def sample_action(self, obs: torch.Tensor, history=None):
        dist, value = self._distribution(obs, history)
        raw_action = dist.sample()
        # 返回给环境的有界动作与 tanh 前的样本，后者会存进缓冲区供 PPO 重新打分。
        action = torch.tanh(raw_action)
        log_prob = _squashed_log_prob(dist, raw_action)
        return action, raw_action, log_prob, value

    def evaluate_actions(self, obs: torch.Tensor, raw_action: torch.Tensor, history=None):
        # 旧动作和历史固定，重算条件概率，仍使用 tanh 的雅可比修正。
        dist, value = self._distribution(obs, history)
        return _squashed_log_prob(dist, raw_action), value
