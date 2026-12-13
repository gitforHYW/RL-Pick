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
    # 7 个动作分量独立，联合概率相乘，在对数空间就变成求和。结果每条观测只剩一个数。
    return (dist.log_prob(raw_action) - log_det).sum(dim=-1)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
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

    @torch.no_grad()
    def sample_action(self, obs: torch.Tensor):
        mean, std, value = self(obs)
        dist = Normal(mean, std)
        raw_action = dist.sample()
        # 返回给环境的有界动作与 tanh 前的样本，后者会存进缓冲区供 PPO 重新打分。
        action = torch.tanh(raw_action)
        log_prob = _squashed_log_prob(dist, raw_action)
        return action, raw_action, log_prob, value

    def evaluate_actions(self, obs: torch.Tensor, raw_action: torch.Tensor):
        # 更新时把旧样本当作已知动作，仅让梯度传回当前网络。
        mean, std, value = self(obs)
        return _squashed_log_prob(Normal(mean, std), raw_action), value
