"""在 Isaac Sim 中回放 RLpick 的 PPO 检查点。"""

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="train_ppo.py 保存的 .pt 文件。")
    parser.add_argument("--num-envs", type=int, default=1, help="同时回放的环境数。")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="指定并行回放的物理和推理设备。")
    parser.add_argument("--episodes", type=int, default=3, help="回放的完整回合数。")
    parser.add_argument("--headless", action="store_true", help="只查看终端里的回合统计。")
    parser.add_argument("--randomize", action="store_true", help="统一模式从自然姿态随机方块和盒子位置。")
    parser.add_argument("--stochastic", action="store_true", help="跟训练时一样为每一步随机采样动作。")
    parser.add_argument("--lift-start", choices=("close","2mm","5mm","10mm","15mm","20mm","short","mid","home"), help="指定抓取抬升回放的起点。")
    parser.add_argument("--cube-range-mm",type=float,help="方块 XY 各轴随机偏移半宽，单位毫米。")
    parser.add_argument("--box-range-mm",type=float,help="盒子 XY 各轴随机偏移半宽，单位毫米。")
    parser.add_argument("--fixed-box",action="store_true",help="固定在 V38 网格中放稳率最高的盒位，仍可随机方块。")
    parser.add_argument("--first-only",action="store_true",help="每个并行环境只统计首个回合。")
    args = parser.parse_args()
    if args.fixed_box and args.box_range_mm is not None:
        parser.error("固定盒位与 --box-range-mm 互斥。")
    if args.first_only:
        args.episodes = args.num_envs
    for value in (args.cube_range_mm,args.box_range_mm):
        if value is not None and (not args.randomize or not 0 <= value < float("inf")):
            parser.error("位置半宽需为非负有限数，并配合 --randomize 使用。")
    if min(args.episodes, args.num_envs) < 1:
        parser.error("回放回合数和环境数至少为 1。")
    if not args.checkpoint.is_file():
        parser.error(f"找不到检查点 {args.checkpoint}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": args.headless})
    try:
        replay(args, app)
        if not args.headless and app.is_running():
            import omni.timeline

            omni.timeline.get_timeline_interface().pause()
            print("回放结束，已暂停在最后一帧。关闭窗口即可退出。", flush=True)
            while app.is_running():
                app.update()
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
    args.persistent = checkpoint.get("persistent")
    args.spatial = checkpoint.get("spatial")
    args.spans = {key: checkpoint[key] for key in ("cube_span","box_span") if key in checkpoint}
    args.legacy_reward = checkpoint.get("reward_version")
    args.mapped_hand = checkpoint.get("policy_version") == 8
    args.forward_lift = checkpoint.get("forward_lift",False)
    for key, value in (("cube_span",args.cube_range_mm),("box_span",args.box_range_mm)):
        if value is not None:
            if not args.forward_lift:
                raise ValueError("该随机半宽参数用于正向抓取与放置环境。")
            args.spans[key] = value / 1000.
    if args.forward_lift and args.lift_start not in (None, "home"):
        raise ValueError("正向课程只从标准姿态出发，请移除 --lift-start 或指定 home。")
    if args.fixed_box:
        if args.spatial is None:
            raise ValueError("--fixed-box 用于 V38 位置修正模型。")
        args.spans.pop("box_span",None)
        args.spans["fixed_box_offset"] = (.0375,.020)
    args.fine_lift = checkpoint.get("fine_lift", False)
    args.pick_lift = checkpoint.get("pick_lift", False)
    args.unified = checkpoint.get("unified", False)
    args.course_level = checkpoint["course"]["level"] if args.unified and checkpoint.get("course") else 2
    if args.unified:
        from rlpick.envs.curriculum import REWARD_VERSION
        if not args.pick_lift and checkpoint.get("reward_version") != REWARD_VERSION:
            print(f"保留旧模型的观测和控制，回放按当前 V{REWARD_VERSION} 奖励计分。", flush=True)
    if args.randomize and not args.unified:
        raise ValueError("--randomize 仅适用于 --unified 检查点。")
    expected = PickPlaceEnv.observation_dim
    expected_actions = PickPlaceEnv.action_dim
    args.legacy_dim = None
    if args.unified:
        from rlpick.envs.policy_io import ACTION_DIM, OBS_DIM, POLICY_VERSION, FORWARD_OBS_DIM
        version = checkpoint.get("policy_version", 1)
        with_pads = args.forward_lift and args.legacy_reward in (28, 29, 31, 32, 34, 35)
        if with_pads:
            if version not in {28: (6,), 29: (7, 8), 31: (8,), 32: (8,), 34: (8,), 35: (8,)}[args.legacy_reward]:
                raise ValueError("策略版本与手指控制方式不匹配。")
            expected_actions = ACTION_DIM
        elif version == 1:
            args.legacy_dim = 93 if checkpoint.get("reward_version", 0) < 13 else 99
        elif version == 2:
            args.legacy_dim = 43
        elif version == 3:
            args.legacy_dim = 53
            expected_actions = 12
        elif version == (5 if args.pick_lift else POLICY_VERSION):
            expected_actions = ACTION_DIM
        else:
            raise ValueError(f"未知的统一策略接口版本 {version}")
        expected = (FORWARD_OBS_DIM + 5 if args.legacy_reward in (34,35) else FORWARD_OBS_DIM) if with_pads else (args.legacy_dim or OBS_DIM)
    if (checkpoint["obs_dim"], checkpoint["act_dim"]) != (expected, expected_actions):
        raise ValueError("检查点的观测维度或动作维度与当前环境不一致。")
    # V17 及更早的模型没有探索配置，继续使用原来的步长与独立噪声。
    args.controller_version = checkpoint.get("controller_version")
    args.exploration = checkpoint.get("exploration", {})
    model = ActorCritic(checkpoint["obs_dim"], checkpoint["act_dim"],
                        xyz_rho=args.exploration.get("xyz_rho", 0.))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    torch.manual_seed(checkpoint["seed"])

    # 新检查点沿用训练时的稳定接触判定和奖励。回放从原位开始，衡量完整任务能力。
    if args.num_envs > 1 or args.device is not None or checkpoint.get("reward_version", 1) >= 2:
        replay_parallel(args, app, model, checkpoint["max_episode_steps"],
                        checkpoint.get("grasp_plan", "side"), checkpoint.get("lift_only", False),
                        checkpoint.get("approach_lift", False), checkpoint.get("simple_lift_reward", False),
                        checkpoint.get("align_only", False), checkpoint.get("full_task", False))
        return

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


def replay_parallel(args, app, model, max_steps, grasp_plan, lift_only, approach_lift, simple_lift_reward, align_only, full_task):
    import torch
    from rlpick.envs.parallel_pick_place_env import ParallelPickPlaceEnv

    device = torch.device("cpu" if args.device == "cpu" else "cuda:0")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查驱动或使用 --device cpu。")
    if args.unified:
        if args.forward_lift:
            from rlpick.envs.forward_lift_env import ForwardLiftEnv as UnifiedPickPlaceEnv
        elif args.pick_lift:
            from rlpick.envs.pick_lift_env import PickLiftEnv as UnifiedPickPlaceEnv
        else:
            from rlpick.envs.unified_pick_place_env import UnifiedPickPlaceEnv
        env = UnifiedPickPlaceEnv(args.num_envs, max_steps=max_steps, render=not args.headless,
                                  device=device, training=False, randomize=args.randomize,
                                  legacy_dim=args.legacy_dim, use_bounded_ik=args.controller_version is not None,
                                  **({"legacy_reward": args.legacy_reward, "mapped_hand": args.mapped_hand, **args.spans} if args.forward_lift else {"fine": True} if args.fine_lift else {}))
        # V19 及更早的检查点没有控制器字段，按原控制器复现当时的运动。
        if args.controller_version not in (None, env.controller_version):
            raise ValueError(f"未知控制器版本 {args.controller_version}")
        env.course.level = args.course_level
        if args.forward_lift:
            env.course.level = min(args.course_level, len(env.course.NAMES)-1)
        elif args.pick_lift and args.lift_start:
            env.course.level = env.course.NAMES.index(args.lift_start)
        if args.exploration:
            env.action_scale[:3] = env.tensor(args.exploration["xyz_scale"])
    else:
        env = ParallelPickPlaceEnv(
            args.num_envs, max_steps=max_steps, render=not args.headless, device=device,
            grasp_plan=grasp_plan,
            lift_only=lift_only,
            approach_lift=approach_lift,
            simple_lift_reward=simple_lift_reward,
            align_only=align_only,
            full_task=full_task,
        )
    if args.unified:
        print(f"回放课程为 {env.course.NAMES[env.course.level]}。", flush=True)
    elif full_task:
        print("完整任务回放。每步都由同一个 PPO 策略控制。", flush=True)
    elif align_only:
        print("自主对准回放，从自然起点开始，达到对准条件后结束。", flush=True)
    elif lift_only and not approach_lift:
        print("抬升专项回放。每回合直接复位到手已对准的位置。", flush=True)
    model.to(device)
    if not args.headless:
        env.frame_camera()
    from rlpick.ppo.actor_critic import xyz_history
    obs = env.reset()
    active_actor = model
    if args.persistent is not None:
        # 一次只加载一个完整检查点。每个并行环境单独记住抬升前的手形。
        from rlpick.ppo.persistent import Persistent, Memory
        policy = Persistent().to(device)
        policy.load_state_dict(args.persistent)
        policy.requires_grad_(False)
        memory = Memory(env)
        draw = policy.sample(args.num_envs, args.stochastic) * policy.scale
        if args.spatial is not None:
            # 每次复位时重新计算位置修正，不能把上一个方块的修正带入新回合。
            from rlpick.ppo.spatial import Spatial, OffsetActor
            layer = Spatial().to(device)
            layer.load_state_dict(args.spatial)
            layer.requires_grad_(False)
            original_draw = draw.clone()
            bias, draw = layer.commands(layer.features(env), original_draw)
            active_actor = OffsetActor(model, bias)
            if args.fixed_box:
                expected_box = env.bin_position.new_tensor([.3475,.19,0.])
                assert torch.allclose(env.bin_position,expected_box.expand_as(env.bin_position))
                print("固定盒位 (0.3475, 0.1900, 0) m，方块随机半宽 (mm)",args.spans["cube_span"]*1000 if args.randomize else 0)
            else:
                print("V38 随机位置半宽（米）",args.spans if args.randomize else "固定位置")
    history = xyz_history(obs) if args.stochastic and model.xyz_rho else None
    returns = torch.zeros(args.num_envs, device=device)
    grasped = torch.zeros_like(returns, dtype=torch.bool)
    counted = torch.zeros_like(grasped)
    completed = 0
    successes = 0
    while completed < args.episodes and app.is_running():
        with torch.no_grad():
            if args.persistent is not None:
                action = memory.action(env, active_actor, obs, draw)
            elif args.stochastic:
                action, raw_action, _, _ = model.sample_action(obs, history)
            else:
                # 默认回放关闭探索，只执行 Actor 输出的确定性动作。
                action = model.actor(obs).tanh()
        next_obs, reward, terminal, timeout, info = env.step(action)
        returns += reward
        grasped |= info["grasped"]
        done = terminal | timeout
        if history is not None:
            history = xyz_history(obs, raw_action, done)
        # 成功环境提前复位后不再重复投票，仍正常推进仿真。
        report = done & ~counted if args.first_only else done
        counted |= done
        for index in report.nonzero(as_tuple=True)[0].tolist():
            completed += 1
            detail = ""
            if args.pick_lift:
                # 净空取连续三步夹持期间的最低值，再取整回合峰值。计分上限为 10 厘米。
                height_cm = info["grasp_clearance"][index].item() * 100
                successes += int(info["success"][index].item())
                detail = f"，夹持净空 {height_cm:.2f} cm，累计抬升成功 {successes}/{completed}"
            if args.legacy_reward in (34,35):
                detail = f"，到盒口 {info['over_bin'][index].item()}，入盒稳定 {info['success'][index].item()}，累计放置 {successes}/{completed}"
            print(
                f"回合 {completed}，环境 {index}，步数 {env.steps[index].item()}，得分 {returns[index].item():.3f}，"
                f"夹持 {grasped[index].item()}，抬升 {info['lifted'][index].item()}，"
                f"本关达标 {info.get('passed', info['success'])[index].item()}，超时 {timeout[index].item()}{detail}",
                flush=True,
            )
            if completed == args.episodes:
                return
        env.reset_done(done)
        if args.persistent is not None and args.stochastic:
            target = original_draw if args.spatial is not None else draw
            target[done] = policy.sample(int(done.sum()), True) * policy.scale
        if args.spatial is not None and done.any():
            bias[done], draw[done] = layer.commands(layer.features(env)[done], original_draw[done])
        obs = torch.where(done[:, None], env.initial_obs, next_obs)
        returns.masked_fill_(done, 0)
        grasped &= ~done


if __name__ == "__main__":
    main()
