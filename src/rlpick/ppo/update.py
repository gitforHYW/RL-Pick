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
    # 旧任务默认关闭。V19 只约束 Actor 自身的输出，保留采样噪声。
    mean_penalty_coef: float = 0.
    mean_limit: float = 1.5
    # 每次采样对应一个旧策略。超过阈值时停止本批剩余优化，0 表示关闭。
    target_kl: float = 0.


def mean_excess_loss(mean: torch.Tensor, limit: float) -> torch.Tensor:
    """每个轴只惩罚超出 ±limit 的部分。先对动作轴求和，再对样本取平均。"""
    # 若均值已进入 tanh 饱和区，直接对压缩前的数值求导仍有恢复梯度。
    return (mean.abs() - limit).clamp_min(0.).square().sum(dim=-1).mean()


@torch.no_grad()
def saturation_metrics(model: ActorCritic, batch: RolloutBatch) -> dict:
    """比较同一批观测下无噪声动作和训练实采动作，避免把探索误判为策略饱和。"""
    # 每个元素是该动作轴在整批中绝对值超过 0.95 的比例。
    policy = (model.actor(batch.observations).tanh().abs() > .95).float().mean(0)
    sampled = (batch.raw_actions.tanh().abs() > .95).float().mean(0)
    return {
        "xyz_saturation_rate": policy[:3].tolist(),
        "sampled_xyz_saturation_rate": sampled[:3].tolist(),
        "rotation_saturation_rate": policy[3:6].mean().item(),
        "hand_saturation_rate": policy[6:].mean().item(),
    }


def update_ppo(
    model: ActorCritic, optimizer: torch.optim.Optimizer, batch: RolloutBatch, config: PPOConfig
) -> dict[str, float]:
    # batch.old_log_probs 固定为采样时的值，每个小批次都用当前网络给同一动作重新打分。
    count = len(batch.observations)
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "approx_kl": 0.0, "clip_fraction": 0.0}
    samples = steps = 0
    stopped = False
    if config.target_kl:
        # 固定本轮更新前的完整高斯分布。标准差可能是参数的展开视图，因此显式复制。
        with torch.no_grad():
            dist, _ = model._distribution(batch.observations, batch.histories)
            reference = torch.distributions.Normal(dist.loc.clone(), dist.scale.clone())
    for _ in range(config.epochs):
        indices = torch.randperm(count, device=batch.observations.device)
        for selection in indices.split(config.minibatch_size):
            history = None if batch.histories is None else batch.histories[selection]
            log_prob, value = model.evaluate_actions(
                batch.observations[selection], batch.raw_actions[selection], history
            )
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
            if config.mean_penalty_coef:
                # 重新读取当前小批次的原始均值，既不引入历史残差，也不改变 PPO 概率比。
                mean = model.actor(batch.observations[selection])
                penalty = config.mean_penalty_coef * mean_excess_loss(mean, config.mean_limit)
                loss = loss + penalty
                totals["mean_penalty"] = totals.get("mean_penalty", 0.) + penalty.item() * len(selection)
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
            steps += 1
            if config.target_kl:
                # 同一个可逆 tanh 不改变 KL。按动作维求和，按整批观测求均值。
                with torch.no_grad():
                    current, _ = model._distribution(batch.observations, batch.histories)
                    kl = torch.distributions.kl_divergence(reference, current).sum(-1).mean().item()
                if kl >= config.target_kl:
                    stopped = True
                    break
        if stopped:
            break
    metrics = {name: value / samples for name, value in totals.items()}
    if config.target_kl:
        metrics.update(target_kl=config.target_kl, final_kl=kl, kl_early_stop=stopped, optimizer_steps=steps)
    return metrics
