"""RLpick 的 PPO 训练入口。"""

import argparse
from collections import Counter
import json
import sys
import tempfile
from pathlib import Path


def main() -> None:
    # parse_args() 把终端参数变成 args 对象。store_true 表示写了这个开关就取 True。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="只运行物理仿真，不开窗口。")
    parser.add_argument("--updates", type=int, default=200, help="采集并更新 PPO 的次数。")
    parser.add_argument("--rollout-steps", type=int, default=512, help="每次更新前采集的策略步数。")
    parser.add_argument("--max-episode-steps", type=int, default=450, help="单个回合的最大策略步数。")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Adam 学习率。")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="策略网络与优化器的设备。")
    parser.add_argument("--seed", type=int, default=42, help="PyTorch 采样和打乱数据的随机种子。")
    parser.add_argument("--save-every", type=int, default=10, help="每隔多少次更新保存模型。")
    parser.add_argument("--log-dir", type=Path, default=Path("logs/ppo"), help="训练输出的父目录。")
    args = parser.parse_args()
    if min(args.updates, args.max_episode_steps, args.save_every) < 1 or args.rollout_steps < 2:
        parser.error("更新次数、回合步数和保存间隔至少为 1，采样步数至少为 2。")
    if not 0.0 < args.learning_rate < float("inf"):
        parser.error("学习率必须是有限正数。")

    project_dir = Path(__file__).resolve().parents[1]
    # 把 src 加入搜索路径，因而可以直接从终端运行脚本。
    sys.path.insert(0, str(project_dir / "src"))
    from isaacsim import SimulationApp

    # Isaac Sim 的扩展必须在 SimulationApp 启动后才导入。
    app = SimulationApp({"headless": args.headless})
    try:
        train(args, project_dir, app)
    except KeyboardInterrupt:
        print("训练已中断。此前写出的检查点可以回放。", flush=True)
    except Exception:
        # Kit 的快速退出可能终止 Python 进程，先打印错误再关闭应用。
        import traceback

        traceback.print_exc()
        app.close()
        raise
    app.close()


def train(args: argparse.Namespace, project_dir: Path, app) -> None:
    import torch
    from rlpick.envs.pick_place_env import PickPlaceEnv
    from rlpick.ppo.actor_critic import ActorCritic
    from rlpick.ppo.rollout_buffer import RolloutBuffer, Transition
    from rlpick.ppo.update import PPOConfig, update_ppo

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cpu":
        # 单环境每次只推理一条观测，限制线程数以减少小矩阵计算的调度开销。
        torch.set_num_threads(1)
    env = PickPlaceEnv(max_steps=args.max_episode_steps, render=not args.headless)
    if not args.headless:
        from isaacsim.core.utils.viewports import set_camera_view

        set_camera_view(eye=[1.15, -0.95, 0.80], target=[0.26, 0.0, 0.10])

    # obs_dim 和 act_dim 直接读取环境的接口，当前分别为 83 和 7。
    model = ActorCritic(env.observation_dim, env.action_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    config = PPOConfig()
    buffer = RolloutBuffer()

    # 相对输出目录以项目根目录为基准。mkdtemp 每次生成不同的子目录，避免覆盖以前的结果。
    log_root = project_dir / args.log_dir
    log_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=log_root))
    print(f"训练输出目录 {run_dir}", flush=True)

    observation, _ = env.reset()
    episode_return = 0.0
    episode_grasped = False
    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for update in range(1, args.updates + 1):
            # completed 只统计本批采样期间结束的回合。跨批回合的累计奖励在外层保留。
            completed = []
            # 统计当前采样批次，哪怕回合还没结束，也能看出策略停在哪个阶段。
            phase_steps = Counter()
            reward_sums = Counter()
            for _ in range(args.rollout_steps):
                if not app.is_running():
                    return
                obs_tensor = torch.from_numpy(observation)
                # unsqueeze(0) 把 [83] 变成 [1, 83]，给网络增加大小为 1 的批维度。
                action, raw_action, log_prob, value = model.sample_action(obs_tensor.unsqueeze(0).to(device))
                # 仿真环境接收 [7] 的 NumPy 数组，PPO 缓冲区保留 tanh 前的动作。
                next_obs, reward, terminated, truncated, info = env.step(action[0].cpu().numpy())
                next_value = 0.0
                if not terminated:
                    # 在 reset 前读取最后状态的价值。超时仍用这个值补齐，成功和失败则用 0。
                    with torch.no_grad():
                        next_input = torch.from_numpy(next_obs).unsqueeze(0).to(device)
                        next_value = model.critic(next_input).item()
                buffer.add(Transition(
                    obs=obs_tensor,
                    raw_action=raw_action[0].cpu(),
                    old_log_prob=log_prob.item(),
                    value=value.item(),
                    reward=reward,
                    next_value=next_value,
                    terminated=terminated,
                    truncated=truncated,
                ))
                observation = next_obs
                phase_steps[info["phase"]] += 1
                # Counter.update 接受字典，逐项累加正奖励和负惩罚。
                reward_sums.update(info["rewards"])
                episode_return += reward
                episode_grasped |= info["grasped"]
                if terminated or truncated:
                    completed.append({
                        "return": episode_return,
                        "length": info["step"],
                        "grasped": episode_grasped,
                        "lifted": info["lifted"],
                        "success": info["success"],
                    })
                    observation, _ = env.reset()
                    episode_return = 0.0
                    episode_grasped = False

            # 在同一个策略下采完整批数据后才开始更新。下一轮会用更新后的网络重新采样。
            batch = buffer.make_batch(gamma=0.99, gae_lambda=0.95, device=device)
            metrics = update_ppo(model, optimizer, batch, config)
            buffer.clear()
            total_steps = update * args.rollout_steps
            metrics.update(update=update, total_steps=total_steps, completed_episodes=len(completed))
            # 布尔值求和时 True 算 1，所以平均值就是发生比例。没有结束的回合时记为 null。
            for key in ("return", "length", "grasped", "lifted", "success"):
                metrics[f"mean_episode_{key}"] = (
                    sum(episode[key] for episode in completed) / len(completed) if completed else None
                )
            metrics["phase_steps"] = dict(phase_steps)
            metrics["reward_sums"] = dict(reward_sums)
            line = json.dumps(metrics)
            log.write(line + "\n")
            print(line, flush=True)

            if update % args.save_every == 0 or update == args.updates:
                checkpoint = run_dir / f"model_{update:04d}.pt"
                # 先写临时文件，再一次性改名，让回放只读到完整的检查点。
                temporary = checkpoint.with_suffix(".tmp")
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "obs_dim": env.observation_dim,
                    "act_dim": env.action_dim,
                    "max_episode_steps": args.max_episode_steps,
                    "update": update,
                    "total_steps": total_steps,
                    "seed": args.seed,
                }, temporary)
                temporary.replace(checkpoint)
                print(f"已保存检查点 {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
