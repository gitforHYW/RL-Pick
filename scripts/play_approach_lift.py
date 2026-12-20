"""从自然姿态回放接近策略和冻结的 PPO 抬升策略。"""

import argparse
from pathlib import Path
import sys
from time import perf_counter, sleep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--lift-checkpoint", type=Path, help="使用另一个从已对准起点训练的 PPO 检查点。")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if not args.checkpoint.is_file() or min(args.episodes, args.num_envs) < 1:
        parser.error("请指定有效的检查点，以及正的环境数和回合数。")
    if args.lift_checkpoint is not None and not args.lift_checkpoint.is_file():
        parser.error(f"找不到抬升检查点 {args.lift_checkpoint}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": args.headless})
    try:
        play(args, app)
    except KeyboardInterrupt:
        pass
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


def play(args, app):
    import torch
    from rlpick.envs.parallel_pick_place_env import ParallelPickPlaceEnv
    from rlpick.ppo.actor_critic import ActorCritic
    from rlpick.sim.approach_lift import (
        EPISODE_STEPS, LIFT_STEPS, approach_network, evaluate_approach, evaluate_ppo_pair,
    )

    device = torch.device("cuda:0")
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    ppo_approach = saved.get("align_only", False)
    approach_limit = saved["max_episode_steps"] if ppo_approach else EPISODE_STEPS - LIFT_STEPS
    if ppo_approach:
        if args.lift_checkpoint is None:
            raise ValueError("自主对准检查点需要用 --lift-checkpoint 指定抬升 PPO。")
        align = ActorCritic(83, 7).to(device).eval()
        align.load_state_dict(saved["model_state_dict"])
        approach = lambda obs: align.actor(obs).tanh()
    else:
        approach = approach_network().to(device).eval()
        approach.load_state_dict(saved["approach"])
    lift = ActorCritic(83, 7).to(device).eval()
    lift_state = saved.get("lift")
    if args.lift_checkpoint is not None:
        override = torch.load(args.lift_checkpoint, map_location=device, weights_only=True)
        if (override.get("grasp_plan") != "top" or not override.get("lift_only")
                or override.get("approach_lift") or override.get("align_only")):
            raise ValueError("替换用的检查点须从已对准起点训练俯抓抬升。")
        lift_state = override["model_state_dict"]
    lift.load_state_dict(lift_state)

    env = ParallelPickPlaceEnv(args.num_envs, max_steps=approach_limit + LIFT_STEPS, render=not args.headless,
                               device=device, grasp_plan="top", lift_only=True, approach_lift=not ppo_approach,
                               align_only=ppo_approach)
    if not args.headless:
        env.frame_camera()

    next_frame = perf_counter()

    def render_check():
        nonlocal next_frame
        if not app.is_running():
            raise KeyboardInterrupt
        if not args.headless:
            # GPU 可能在一秒内推进数秒物理。窗口回放按仿真时间播放，便于观察手指动作。
            next_frame += env.dt
            delay = next_frame - perf_counter()
            if delay > 0:
                sleep(delay)
            else:
                next_frame = perf_counter()

    completed = aligned = lifted = 0
    while completed < args.episodes:
        next_frame = perf_counter()
        if ppo_approach:
            handoff, success, peak = evaluate_ppo_pair(
                env, approach, lambda obs: lift.actor(obs).tanh(), approach_limit, emit=render_check,
            )
        else:
            handoff, success, peak = evaluate_approach(
                env, approach, lambda obs: lift.actor(obs).tanh(), emit=render_check,
            )
        for switch, result, height in zip(handoff.tolist(), success.tolist(), peak.tolist()):
            if completed >= args.episodes:
                break
            completed += 1
            aligned += switch > 0
            lifted += result
            time_text = f"{(switch - 1) * env.dt:.2f} 秒" if switch > 0 else "未对准"
            print(f"回合 {completed}，交接 {time_text}，抬升 {height * 100:.2f} cm，成功 {result}", flush=True)
    print(f"自然起点确定性回放，对准 {aligned}/{completed}，成功抬升 {lifted}/{completed}。", flush=True)
    if not args.headless:
        env.world.pause()
        print("回放结束，已暂停在最后一帧。关闭窗口即可退出。", flush=True)
        while app.is_running():
            app.update()


if __name__ == "__main__":
    main()
