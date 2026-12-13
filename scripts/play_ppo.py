"""在 Isaac Sim 中回放 RLpick 的 PPO 检查点。"""

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="train_ppo.py 保存的 .pt 文件。")
    parser.add_argument("--episodes", type=int, default=3, help="回放的完整回合数。")
    parser.add_argument("--headless", action="store_true", help="只查看终端里的回合统计。")
    parser.add_argument("--stochastic", action="store_true", help="跟训练时一样为每一步随机采样动作。")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("回放回合数至少为 1。")
    if not args.checkpoint.is_file():
        parser.error(f"找不到检查点 {args.checkpoint}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": args.headless})
    try:
        replay(args, app)
    except KeyboardInterrupt:
        pass
    except Exception:
        import traceback

        traceback.print_exc()
        app.close()
        raise
    app.close()


def replay(args: argparse.Namespace, app) -> None:
    import torch
    from rlpick.envs.pick_place_env import PickPlaceEnv
    from rlpick.ppo.actor_critic import ActorCritic

    # 即使训练用 CUDA，map_location="cpu" 也把权重加载到 CPU。单条观测在 CPU 推理即可。
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (checkpoint["obs_dim"], checkpoint["act_dim"]) != (PickPlaceEnv.observation_dim, PickPlaceEnv.action_dim):
        raise ValueError("检查点的观测维度或动作维度与当前环境不一致。")
    model = ActorCritic(checkpoint["obs_dim"], checkpoint["act_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    torch.manual_seed(checkpoint["seed"])

    env = PickPlaceEnv(max_steps=checkpoint["max_episode_steps"], render=not args.headless)
    if not args.headless:
        from isaacsim.core.utils.viewports import set_camera_view

        set_camera_view(eye=[1.15, -0.95, 0.80], target=[0.26, 0.0, 0.10])

    print(f"已加载第 {checkpoint['update']} 次更新的策略", flush=True)
    for episode in range(1, args.episodes + 1):
        observation, _ = env.reset()  # 每回合将机械臂和方块恢复到配置中的初始位置。
        episode_return = 0.0
        grasped = False
        while app.is_running():
            obs = torch.from_numpy(observation).unsqueeze(0)
            # 回放只推理。默认取 tanh(mean)，便于观察同一个检查点的典型动作。
            with torch.no_grad():
                if args.stochastic:
                    action, _, _, _ = model.sample_action(obs)
                else:
                    mean, _, _ = model(obs)
                    action = torch.tanh(mean)
            observation, reward, terminated, truncated, info = env.step(action[0].numpy())
            episode_return += reward
            grasped |= info["grasped"]
            if terminated or truncated:
                print(
                    f"回合 {episode}，步数 {info['step']}，得分 {episode_return:.3f}，"
                    f"夹持 {grasped}，抬升 {info['lifted']}，成功 {info['success']}，超时 {truncated}",
                    flush=True,
                )
                break
        else:
            # while 在窗口关闭时结束，直接退出，无需重置下一个回合。
            return


if __name__ == "__main__":
    main()
