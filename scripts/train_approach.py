"""用规划轨迹监督学习张手接近，并验证与已有抬升策略的交接。"""

import argparse
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lift-checkpoint", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=4, help="采集状态及重新拟合的次数。")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.lift_checkpoint.is_file() or min(args.num_envs, args.rounds) < 1:
        parser.error("请指定有效的抬升检查点，以及正的环境数和训练轮数。")

    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project / "src"))
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        train(project, args)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


def train(project, args):
    import torch
    from torch.nn import functional as F
    from rlpick.envs.parallel_pick_place_env import ParallelPickPlaceEnv
    from rlpick.ppo.actor_critic import ActorCritic
    from rlpick.sim.approach_lift import (
        APPROACH_STEPS, EPISODE_STEPS, HOLD_STEPS, approach_network, evaluate_approach,
        ready_to_grasp, teacher_action,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    env = ParallelPickPlaceEnv(args.num_envs, max_steps=EPISODE_STEPS, render=False, device=device,
                               grasp_plan="top", lift_only=True, approach_lift=True)
    model = approach_network().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=8e-4)
    saved = torch.load(args.lift_checkpoint, map_location=device, weights_only=True)
    if not saved.get("lift_only") or saved.get("approach_lift"):
        raise ValueError("请使用从已对准起点训练的独立抬升检查点。")
    lift_model = ActorCritic(saved["obs_dim"], saved["act_dim"]).to(device)
    lift_model.load_state_dict(saved["model_state_dict"])
    lift_model.eval()
    def lift_actor(obs):
        return lift_model.actor(obs).tanh()

    root = project / "logs" / "approach_handoff"
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run_", dir=root))
    print(f"OUTPUT {run}", flush=True)
    data, labels = [], []
    for round_index in range(args.rounds):
        obs = env.reset()
        initial_cube = obs[:, 44:47] + obs[:, 51:54]
        stable = torch.zeros_like(env.steps)
        reached = torch.zeros_like(env.lifted)
        # 第一批模仿教师。随后用策略走到的状态补采标签，让网络学会纠正自身偏差。
        teacher_weight = (1.0, .65, .35, .15)[min(round_index, 3)]
        with torch.no_grad():
            for step in range(APPROACH_STEPS):
                expert = teacher_action(env, step)
                data.append(obs.clone())
                labels.append(expert)
                action = torch.lerp(model(obs), expert, teacher_weight)
                # 留一个无扰动副本用于验证教师，其余轨迹采集小幅跟踪误差。
                noise = .035 * torch.randn_like(action)
                noise[0].zero_()
                obs, _, _, _, _ = env.step((action + noise).clamp(-1, 1))
                ready = ready_to_grasp(env, env._state(), initial_cube)
                stable = torch.where(ready, stable + 1, 0)
                reached |= stable >= HOLD_STEPS
        print(f"COLLECT {round_index + 1} teacher_weight={teacher_weight} aligned={int(reached.sum())}/{env.num_envs}",
              flush=True)
        if round_index == 0 and not reached[0]:
            raise RuntimeError("教师使用环境动作接口时未通过交接判定。")

        x = torch.cat(data)
        y = torch.cat(labels)
        # 对手指动作提高权重，减少策略在下降前提早闭合或未完全张开的情况。
        weights = env.tensor([1, 1, 1, 1, 1, 1, 2])
        for _ in range(480):
            indices = torch.randint(len(x), (768,), device=device)
            loss = F.mse_loss(model(x[indices]) * weights, y[indices] * weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        handoff, success, peak = evaluate_approach(env, model, lift_actor)
        print(f"VALIDATE {round_index + 1} aligned={int((handoff > 0).sum())}/{env.num_envs} "
              f"lifted={int(success.sum())}/{env.num_envs} peak_cm={(100 * peak).mean().item():.2f} "
              f"loss={loss.item():.5f}", flush=True)
        torch.save({"approach": model.state_dict(), "lift": lift_model.state_dict(),
                    "round": round_index + 1, "aligned": int((handoff > 0).sum()),
                    "success": int(success.sum())}, run / f"model_{round_index + 1:02d}.pt")


if __name__ == "__main__":
    main()
