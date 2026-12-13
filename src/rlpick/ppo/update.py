"""根据采样缓冲区中的数据更新 PPO 的 Actor 和 Critic。"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .actor_critic import ActorCritic
from .rollout_buffer import RolloutBatch


@dataclass(frozen=True)
class PPOConfig:
    # 每批旧策略数据重复使用 epochs 次，每次重新打乱。
    epochs: int = 4
    minibatch_size: int = 128
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 0.5


def update_ppo(
    model: ActorCritic, optimizer: torch.optim.Optimizer, batch: RolloutBatch, config: PPOConfig
) -> dict[str, float]:
    # batch.old_log_probs 固定为采样时的值，每个小批次都用当前网络给同一动作重新打分。
    count = len(batch.observations)
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "approx_kl": 0.0, "clip_fraction": 0.0}
    samples = 0
    for _ in range(config.epochs):
        indices = torch.randperm(count, device=batch.observations.device)
        for selection in indices.split(config.minibatch_size):
            log_prob, value = model.evaluate_actions(batch.observations[selection], batch.raw_actions[selection])
            log_ratio = log_prob - batch.old_log_probs[selection]
            ratio = log_ratio.exp()
            advantage = batch.advantages[selection]
            # ratio 是新策略概率除以旧策略概率。取裁剪前后较小的收益，
            # 让概率比率朝有利方向变化过多时，策略不再因此拿到额外收益。
            unclipped = ratio * advantage
            clipped = ratio.clamp(1.0 - config.clip_ratio, 1.0 + config.clip_ratio) * advantage
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = F.mse_loss(value, batch.returns[selection])
            # Actor 要最大化收益，所以对策略目标取负号；Critic 要最小化预测误差。
            loss = policy_loss + config.value_coef * value_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("PPO produced a non-finite loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # 梯度裁剪限制一次更新的全局幅度，和上面的策略概率比率裁剪作用不同。
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()

            # 统计量按样本数加权，因为最后一个小批次可能比其余小批次短。
            with torch.no_grad():
                stats = {
                    "policy_loss": policy_loss,
                    "value_loss": value_loss,
                    "approx_kl": ((ratio - 1.0) - log_ratio).mean(),
                    "clip_fraction": ((ratio - 1.0).abs() > config.clip_ratio).float().mean(),
                }
                for name, value in stats.items():
                    totals[name] += value.item() * len(selection)
            samples += len(selection)
    return {name: value / samples for name, value in totals.items()}
