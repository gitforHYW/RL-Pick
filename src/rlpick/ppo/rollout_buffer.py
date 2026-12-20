"""保存一批仿真交互数据，并计算优势和价值目标。"""

from dataclasses import dataclass

import torch


@dataclass
class Transition:
    # 每条记录包含同一时刻所有环境的数据。标量形式也用于单环境调用者。
    obs: torch.Tensor
    raw_action: torch.Tensor
    old_log_prob: torch.Tensor | float
    value: torch.Tensor | float
    reward: torch.Tensor | float
    next_value: torch.Tensor | float
    terminated: torch.Tensor | bool
    truncated: torch.Tensor | bool
    history: torch.Tensor | None = None


@dataclass
class RolloutBatch:
    # 训练使用整批张量。第一维包含所有采样时刻和环境。
    observations: torch.Tensor
    raw_actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    histories: torch.Tensor | None = None


class RolloutBuffer:
    def __init__(self):
        # 空列表。每收集一步，就往列表末尾加一条记录。
        self.steps: list[Transition] = []

    def add(self, transition: Transition) -> None:
        self.steps.append(transition)

    def clear(self) -> None:
        # 一批数据用于完成 PPO 更新后，清空它，再开始收集下一批。
        self.steps.clear()

    def make_batch(self, gamma: float, gae_lambda: float, device: torch.device) -> RolloutBatch:
        # gamma 是折扣率，gae_lambda 决定后续误差对当前优势的影响。反向遍历时间，
        # 因为第 t 步的优势需要第 t+1 步的优势才能算出来。
        if not self.steps:
            raise ValueError("Cannot calculate GAE for an empty rollout.")
        def stack(field: str, dtype=torch.float32):
            return torch.stack([
                torch.as_tensor(getattr(step, field), dtype=dtype, device=device) for step in self.steps
            ])

        # 先在 [时间, 环境] 上做 GAE。每个环境都有自己的递推和结束标志。
        values = stack("value")
        terminated = stack("terminated", torch.bool)
        done = terminated | stack("truncated", torch.bool)
        delta = stack("reward") + gamma * stack("next_value").masked_fill(terminated, 0) - values
        advantages = torch.empty_like(values)
        carry = torch.zeros_like(values[0])
        for index in range(len(self.steps) - 1, -1, -1):
            carry = delta[index] + gamma * gae_lambda * carry.masked_fill(done[index], 0)
            advantages[index] = carry

        # 超时仍使用复位前的价值估计，只在这里将环境与时间合并成 PPO 样本维。
        returns = (advantages + values).flatten()
        normalized = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        observations = stack("obs")
        actions = stack("raw_action")
        # 按与动作相同的时间、环境顺序展平，随机打乱小批次后仍能找到对应的上一帧。
        histories = None if self.steps[0].history is None else stack("history").flatten(0, 1)
        return RolloutBatch(
            histories=histories,
            observations=observations.reshape(-1, observations.shape[-1]),
            raw_actions=actions.reshape(-1, actions.shape[-1]),
            old_log_probs=stack("old_log_prob").flatten(),
            advantages=normalized.flatten(),
            returns=returns,
        )
