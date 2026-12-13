"""保存一批仿真交互数据，并计算优势和价值目标。"""

from dataclasses import dataclass

import torch


@dataclass
class Transition:
    # 一条 Transition 表示一次环境交互。
    # 单环境下，obs 的形状是 [83]，raw_action 的形状是 [7]。
    obs: torch.Tensor
    raw_action: torch.Tensor
    old_log_prob: float
    value: float
    reward: float
    next_value: float
    terminated: bool
    truncated: bool


@dataclass
class RolloutBatch:
    # 训练使用整批张量。所有字段的第一维都是采样步数。
    observations: torch.Tensor
    raw_actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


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
        advantages = torch.empty(len(self.steps), dtype=torch.float32)
        carry = 0.0
        for index in range(len(self.steps) - 1, -1, -1):
            step = self.steps[index]
            # 真正终止之后没有未来价值。超时对应的最后一个状态仍由 Critic 估值。
            bootstrap = 0.0 if step.terminated else step.next_value
            delta = step.reward + gamma * bootstrap - step.value
            # 成功、失败、超时都会接到一个新回合，所以任何一种结束都切断优势递推。
            if step.terminated or step.truncated:
                carry = 0.0
            carry = delta + gamma * gae_lambda * carry
            advantages[index] = carry

        # 价值网络拟合未归一化的目标回报。优势归一化只用于减少 Actor 更新的尺度波动。
        values = torch.tensor([step.value for step in self.steps], dtype=torch.float32)
        returns = advantages + values
        normalized = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return RolloutBatch(
            observations=torch.stack([step.obs for step in self.steps]).to(device),
            raw_actions=torch.stack([step.raw_action for step in self.steps]).to(device),
            old_log_probs=torch.tensor([step.old_log_prob for step in self.steps], dtype=torch.float32, device=device),
            advantages=normalized.to(device),
            returns=returns.to(device),
        )
