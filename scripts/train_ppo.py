"""RLpick 的 PPO 训练入口。"""

import argparse
import math
import json
import sys
import tempfile
from time import perf_counter
from pathlib import Path


def main() -> None:
    # parse_args() 把终端参数变成 args 对象。store_true 表示写了这个开关就取 True。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="只运行物理仿真，不开窗口。")
    parser.add_argument("--no-curriculum", action="store_true", help="所有回合都从原位开始，便于对照。")
    parser.add_argument("--grasp-plan", choices=("top", "side"), default="side", help="选择俯抓或原侧抓任务。")
    parser.add_argument("--lift-only", action="store_true", help="从张手对准起步，只练夹持和抬升。")
    parser.add_argument("--simple-lift-reward", action="store_true", help="抬升只用首次夹持、高度进展和成功三项奖励。")
    parser.add_argument("--approach-lift", action="store_true", help="加入从自然姿态接近方块，成功仍按夹持抬升判定。")
    parser.add_argument("--align-only", action="store_true", help="纯 PPO 从自然姿态学习张手对准。")
    parser.add_argument("--unified", action="store_true", help="单策略末端增量与九维手指控制，按成功率自动调整课程。")
    parser.add_argument("--full-task", action="store_true", help="用同一个策略完成从自然起点到放入盒子的整个回合。")
    parser.add_argument("--self-curriculum", action="store_true", help="从同一策略实际到达的对准和抬升状态补练。")
    parser.add_argument("--num-envs", type=int, default=64, help="同一物理场景中的并行环境数。")
    parser.add_argument("--minibatch-size", type=int, default=1024, help="每个 PPO 小批次的样本数。")
    parser.add_argument("--resume", type=Path, help="加载 .pt 中的策略、价值网络和 Adam 状态。")
    parser.add_argument("--initialize-from", type=Path, help="用上一阶段的网络权重开始新训练，重新建立优化器。")
    parser.add_argument("--updates", type=int, default=200, help="本次新增的 PPO 更新次数。")
    parser.add_argument("--rollout-steps", type=int, default=32, help="每次更新前每个环境采集的策略步数。")
    parser.add_argument("--max-episode-steps", type=int, default=None, help="单个回合的最大策略步数。")
    parser.add_argument("--learning-rate", type=float, default=None, help="Adam 学习率，统一任务默认 1e-4，旧任务 3e-4。")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="物理仿真和 PPO 共用的设备。")
    parser.add_argument("--seed", type=int, default=42, help="PyTorch 采样和打乱数据的随机种子。")
    parser.add_argument("--save-every", type=int, default=10, help="每隔多少次更新保存模型。")
    parser.add_argument("--log-dir", type=Path, default=Path("logs/ppo"), help="训练输出的父目录。")
    parser.add_argument("--pick-lift", action="store_true", help="四个起点只练自主抓取抬升。")
    parser.add_argument("--fine-lift", action="store_true", help="从 2 mm 开始，混合复习并按独立回放晋级。")
    parser.add_argument("--forward-lift",action="store_true",help="V31 标准姿态单策略正向课程。")
    parser.add_argument("--eval-every",type=int,default=0,help="正向课程独立评估的最小更新间隔，0 使用原间隔。")
    parser.add_argument("--opposed-lift", action="store_true", help="V32 标准姿态，增加指腹方向软约束。")
    parser.add_argument("--target-kl", type=float, default=0., help="整批策略 KL 提前停止阈值，0 关闭。")
    parser.add_argument("--carry-place",action="store_true",help="V35 从标准姿态抓取、搬运并放入盒子。")
    args = parser.parse_args()
    if args.carry_place:
        args.opposed_lift = True
    if not 0 <= args.target_kl < float("inf"):
        parser.error("KL 阈值须为有限非负数。")
    if args.opposed_lift:
        args.forward_lift = True
    if args.max_episode_steps is None:
        args.max_episode_steps = 180 if args.forward_lift else 450
    if args.forward_lift:
        if args.fine_lift or (args.initialize_from and not args.carry_place) or args.max_episode_steps < 180:
            parser.error("正向课程从零或同版本续训，请移除 --fine-lift 和 --initialize-from，基础步数至少 180。")
        args.pick_lift = True
    if args.fine_lift:
        args.pick_lift = True
        if args.num_envs < 2:
            parser.error("独立测试至少需要两个环境。")
    if args.pick_lift:
        args.unified = True
        if args.no_curriculum:
            parser.error("请移除 --no-curriculum。")
    if args.learning_rate is None:
        args.learning_rate = 1e-4 if args.unified else 3e-4
    if args.unified:
        if any((args.full_task, args.lift_only, args.simple_lift_reward, args.approach_lift,
                args.align_only, args.self_curriculum)):
            parser.error("--unified 不与旧任务开关混用。")
        args.grasp_plan = "top"
    if args.self_curriculum and not args.full_task:
        parser.error("--self-curriculum 需要 --full-task。")
    if args.full_task:
        if args.align_only or args.approach_lift or args.simple_lift_reward:
            parser.error("--full-task 单独启用完整任务。")
        args.lift_only = True  # 沿用俯抓手指动作和带保持的关节控制。
        args.no_curriculum = True
    if args.align_only:
        if args.approach_lift or args.simple_lift_reward or args.initialize_from:
            parser.error("--align-only 单独训练对准，可续训同模式检查点。")
        args.lift_only = True
        args.no_curriculum = True
    if args.approach_lift:
        args.lift_only = True
    if args.simple_lift_reward and (not args.lift_only or args.approach_lift):
        parser.error("--simple-lift-reward 需要 --lift-only，且不能与 --approach-lift 合用。")
    if args.lift_only and (args.grasp_plan != "top" or
                          (args.no_curriculum and not (args.approach_lift or args.align_only or args.full_task))):
        parser.error("抬升练习需要 --grasp-plan top。从对准起点练习时应保留课程起点。")
    if args.resume and args.initialize_from:
        parser.error("--resume 和 --initialize-from 只能选一个。")
    if args.resume and not args.resume.is_file():
        parser.error(f"找不到续训检查点 {args.resume}")
    if args.initialize_from and not args.initialize_from.is_file():
        parser.error(f"找不到初始化检查点 {args.initialize_from}")
    if min(args.updates, args.max_episode_steps, args.save_every, args.num_envs, args.minibatch_size) < 1 or args.rollout_steps < 2:
        parser.error("环境数、更新次数、回合步数、保存间隔和小批次大小至少为 1，采样步数至少为 2。")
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


def restore_checkpoint(path, model, optimizer, learning_rate, env, grasp_plan, exploration):
    """恢复上次更新完成时的网络与 Adam 动量，返回累计轮数和采样步数。"""
    import torch

    # 先加载到 CPU，load_state_dict 会将参数和优化器状态放到模型所在设备。
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if "persistent" in saved:
        raise ValueError("V36 包含持续动作参数，请用 experiments/v36/train.py --resume 续训。")
    if (saved.get("grasp_plan", "side"), saved.get("lift_only", False), saved.get("approach_lift", False),
        saved.get("simple_lift_reward", False), saved.get("align_only", False), saved.get("full_task", False),
        saved.get("self_curriculum", False)) != (
        grasp_plan, env.lift_only, env.approach_lift, env.simple_lift_reward, env.align_only, env.full_task,
        env.self_curriculum,
    ):
        raise ValueError("检查点的抓取方案或训练模式与本次命令不符。")
    if hasattr(env, "course") and saved.get("policy_version") != env.policy_version:
        raise ValueError("当前策略接口与检查点不匹配。旧模型可回放，请从零训练新策略。")
    if (saved["obs_dim"], saved["act_dim"]) != (model.actor[0].in_features, model.log_std.numel()):
        raise ValueError("检查点的观测或动作维度与当前网络不符。")
    if saved.get("unified", False) != hasattr(env, "course"):
        raise ValueError("检查点控制版本不匹配。")
    if saved.get("unified"):
        from rlpick.envs.curriculum import GAMMA
        if saved["reward_version"] != env.reward_version:
            if hasattr(env, "scorer"):
                raise ValueError("手指控制和奖励已调整，请移除 --resume 从零训练，或选择同版本检查点。")
            raise ValueError("旧奖励检查点请用 --initialize-from 加载网络并重置 Adam 和课程。")
        if saved.get("exploration") != exploration or saved.get("gamma") != GAMMA:
            raise ValueError("探索参数或折扣因子已变化。V21 请从零训练，旧模型仍可回放。")
        if saved.get("controller_version") != env.controller_version:
            raise ValueError("控制器已更换，请从零训练 V20。旧检查点可按原控制器回放。")
        env.restore_course(saved["course"])
    model.load_state_dict(saved["model_state_dict"])
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    # Adam 恢复时也会写回历史学习率。这里让命令行学习率优先。
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    return saved["update"], saved["total_steps"]


def train(args: argparse.Namespace, project_dir: Path, app) -> None:
    import torch
    from rlpick.envs.parallel_pick_place_env import PHASES, STARTS, ParallelPickPlaceEnv
    from rlpick.envs.curriculum import GAMMA
    from rlpick.ppo.actor_critic import ActorCritic, xyz_history
    from rlpick.ppo.rollout_buffer import RolloutBuffer, Transition
    from rlpick.ppo.update import PPOConfig, saturation_metrics, update_ppo

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查驱动或使用 --device cpu。")
    if args.unified:
        if args.forward_lift:
            from rlpick.envs.forward_lift_env import ForwardLiftEnv as UnifiedPickPlaceEnv
        elif args.pick_lift:
            from rlpick.envs.pick_lift_env import PickLiftEnv as UnifiedPickPlaceEnv
        else:
            from rlpick.envs.unified_pick_place_env import UnifiedPickPlaceEnv
        env = UnifiedPickPlaceEnv(args.num_envs, max_steps=args.max_episode_steps, render=not args.headless,
                                  device=device, training=not args.no_curriculum, **({"opposed": True,"place":args.carry_place} if args.opposed_lift else {"fine": True} if args.fine_lift else {}))
    else:
        env = ParallelPickPlaceEnv(
            args.num_envs, curriculum=not args.no_curriculum, max_steps=args.max_episode_steps, render=not args.headless, device=device,
            grasp_plan=args.grasp_plan,
            lift_only=args.lift_only,
            approach_lift=args.approach_lift,
            simple_lift_reward=args.simple_lift_reward,
            align_only=args.align_only,
            full_task=args.full_task,
            self_curriculum=args.self_curriculum,
        )
    if not args.headless:
        env.frame_camera()

    # obs_dim 和 act_dim 直接读取环境的接口，V31 分别为 92 和 15。
    # V21 独立设置手臂与手指的初始噪声。两个标准差均作用于 tanh 压缩之前。
    gamma = GAMMA if args.unified else .99
    exploration = {
        "version": 21, "xyz_rho": .95, "xyz_scale": [.006, .006, .008],
        "arm_initial_std": .6, "hand_initial_std": .08,
    } if args.unified else {}
    if args.pick_lift:
        STARTS = env.STARTS
        exploration = dict(version=22, xyz_rho=0., xyz_scale=[.002, .002, .004],
                           arm_initial_std=.22, hand_initial_std=.25)
    if args.forward_lift:
        # tanh 之前的初始标准差。手臂仍为 0.22，手部九维由 0.25 增至 0.35。
        exploration.update(version=31, hand_initial_std=.35)
    model = ActorCritic(env.observation_dim, env.action_dim,
                        xyz_rho=exploration.get("xyz_rho", 0.)).to(device)
    # 训练版本与探索、奖励版本分开记录。加载检查点会覆盖初始化的网络参数。
    training_version = exploration.get("version") if args.unified else None
    if args.fine_lift:
        training_version = 23
    if args.forward_lift:
        training_version = env.reward_version
    if args.unified:
        env.action_scale[:3] = env.tensor(exploration["xyz_scale"])
        # 标准差来自对应版本的探索配置，V22 的各步独立采样。
        with torch.no_grad():
            model.log_std[:6] = math.log(exploration["arm_initial_std"])
            # 后九维控制手指，V22 使用增量，V21 使用绝对值。log_std 仍由 Adam 学习。
            model.log_std[6:] = math.log(exploration["hand_initial_std"])
            # 小增益正交初始化让 15 个动作均值从零附近开始，Critic 不变。
            torch.nn.init.orthogonal_(model.actor[-1].weight, gain=.01)
            torch.nn.init.zeros_(model.actor[-1].bias)
    if args.lift_only and not (args.align_only or args.full_task):
        with torch.no_grad():
            # 从轻微闭合倾向开始探索，同时减小已对准时机械臂的随机扰动。
            model.actor[-1].bias[-1] = 0.35
            model.log_std[:6] = -1.0
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    start_update, start_steps = 0, 0
    if args.initialize_from:
        initial = torch.load(args.initialize_from, map_location="cpu", weights_only=True)
        if "persistent" in initial:
            raise ValueError("V36 包含持续动作参数，请用 experiments/v36/train.py --resume 续训。")
        if initial.get("unified", False) != args.unified:
            raise ValueError("统一控制与旧控制的观测、开合动作含义不同，不能混用。")
        if initial.get("grasp_plan", "side") != args.grasp_plan or initial.get("lift_only", False) != env.lift_only:
            raise ValueError("初始化检查点的抓取方案或动作控制方式不匹配。")
        if args.unified and initial.get("policy_version") != env.policy_version:
            raise ValueError("旧策略的观测与手形控制不兼容，请从零训练新策略。")
        if args.carry_place and initial.get("reward_version")==32 and initial["obs_dim"]==92:
            # 旧策略保留原有动作；新增输入列从零权重开始，后续 PPO 可以学习盒子位置。
            for key in ("actor.0.weight","critic.0.weight"):
                initial["model_state_dict"][key] = torch.nn.functional.pad(initial["model_state_dict"][key],(0,5))
            initial["obs_dim"] = 97
        if (initial["obs_dim"], initial["act_dim"]) != (env.observation_dim, env.action_dim):
            raise ValueError("初始化检查点维度不匹配。请从零训练或加载同维模型。")
        model.load_state_dict(initial["model_state_dict"])
        if args.unified and initial.get("exploration") != exploration:
            # 从旧模型只迁移权重时，避免旧的高噪声覆盖新的手指探索尺度。
            with torch.no_grad():
                model.log_std[6:] = math.log(exploration["hand_initial_std"])
        print(f"从 {args.initialize_from} 初始化策略与价值网络，使用新的 Adam 优化器。", flush=True)
    if args.resume:
        start_update, start_steps = restore_checkpoint(
            args.resume, model, optimizer, args.learning_rate, env, args.grasp_plan, exploration,
        )
        print(f"从第 {start_update} 轮续训至第 {start_update + args.updates} 轮，"
              f"回合上限 {args.max_episode_steps} 步，学习率 {args.learning_rate}", flush=True)
    config = PPOConfig(minibatch_size=args.minibatch_size, target_kl=args.target_kl,
                       mean_penalty_coef=.01 if args.unified else 0.)
    buffer = RolloutBuffer()

    # 相对输出目录以项目根目录为基准。mkdtemp 每次生成不同的子目录，避免覆盖以前的结果。
    log_root = project_dir / args.log_dir
    log_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=log_root))
    print(f"训练输出目录 {run_dir}", flush=True)

    # 比较同一难度下的独立回放。每个难度保留一份最佳检查点。
    best_by_start = {}
    last_evaluation = 0
    observation = env.reset()
    # 采样批次的边界并非回合边界。历史放在更新循环外，避免每 32 步重置方向。
    history = xyz_history(observation) if args.unified else None
    episode_return = torch.zeros(args.num_envs, device=device)
    episode_length = torch.zeros_like(episode_return)
    episode_grasped = torch.zeros_like(episode_return, dtype=torch.bool)
    if args.pick_lift and not (args.fine_lift or args.forward_lift):
        # 每个副本只投一票。先完成的成功回合不能抢在超时回合前单独触发晋级。
        voted = torch.zeros_like(episode_grasped)
        votes = torch.zeros_like(voted)
    if args.carry_place:
        from rlpick.ppo.retention import Retention, stagger
        # 用同一批固定位置比较更新前后，先保留迁移来的网络。
        baseline = env.evaluate_lift(model)
        guard = Retention(model, optimizer, baseline, start_update)
        (run_dir / "baseline.json").write_text(json.dumps(baseline))
        print("更新前独立回放", baseline, flush=True)
        observation, history = stagger(env, model)
        episode_grasped.copy_(env.lifted)
    episode_metrics = ("return", "length", "success")
    samples_per_update = args.num_envs * args.rollout_steps
    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for local_update in range(1, args.updates + 1):
            update = start_update + local_update
            # 本次训练的前四分之一保持五种起点等量，接着线性减少辅助，最后五分之一只从原位复位。
            # 已经开始的回合继续完成，改变比例只会影响下一次 reset_done。
            progress = (local_update - 1) / max(1, args.updates - 1)
            if env.curriculum and not env.lift_only:
                initial = 1 / len(STARTS)
                env.home_fraction = initial + (1 - initial) * min(1.0, max(0.0, (progress - .25) / .55))
            # 每个起点单独累计回合数、稳定夹持数、抬升数和成功数。
            by_start = torch.zeros((len(STARTS), 4), device=device)
            start_ids = torch.arange(len(STARTS), device=device)
            completed = torch.zeros((), device=device, dtype=torch.long)
            if args.forward_lift:
                stage_passes = torch.zeros_like(completed)
            totals = torch.zeros(len(episode_metrics), device=device)
            phase_steps = torch.zeros(len(PHASES), device=device, dtype=torch.long)
            reward_sums = {}
            if args.unified:
                # 只在一批结束时读取 GPU 统计，避免每步等待 CPU 同步。
                table_steps = torch.zeros((), device=device)
                blocked_steps = torch.zeros_like(table_steps)
                peak_force = torch.zeros_like(table_steps)
                # 单独统计标准起点抓取阶段，防止附近练习的成绩掩盖实际表现。
                home_stats = torch.zeros(3, device=device)
                home_clearance = torch.zeros_like(table_steps)
            start = perf_counter()
            for _ in range(args.rollout_steps):
                if not app.is_running():
                    return
                action, raw_action, log_prob, value = model.sample_action(observation, history)
                next_obs, reward, terminated, truncated, info = env.step(action)
                with torch.no_grad():
                    # 先估计最终观测的价值，再复位已结束的环境。
                    next_value = model.critic(next_obs).squeeze(-1)
                buffer.add(Transition(
                    observation, raw_action, log_prob, value, reward, next_value,
                    # 正向课程比较有限回合收益，预算到期后不再引入下一状态的估值。
                    (terminated | truncated) if args.forward_lift else terminated, truncated, history,
                ))
                done = terminated | truncated
                if args.unified:
                    history = xyz_history(observation, raw_action, done)
                episode_return += reward
                episode_length += 1
                episode_grasped |= info["grasped"]
                if args.pick_lift and not (args.fine_lift or args.forward_lift):
                    votes |= done & ~voted & info["success"]
                    voted |= done
                completed += done.sum()
                if args.forward_lift:
                    stage_passes += (done & info["passed"]).sum()
                outcome = torch.stack((done, done & episode_grasped, done & info["lifted"], done & info["success"]), dim=1)
                by_start += (env.start_id[:, None] == start_ids).float().T @ outcome.float()
                totals += torch.stack((
                    episode_return, episode_length, info["success"],
                )).masked_fill(~done, 0).sum(dim=1)
                phase_steps += (info["phase"][:, None] == env.phase_ids).sum(dim=0)
                for name, term in info["rewards"].items():
                    reward_sums[name] = reward_sums.get(name, 0) + term.sum()
                if args.unified:
                    home_grasp = torch.ones_like(done) if args.pick_lift else (env.start_id == 0) & (info["phase"] == 0)
                    home_stats += torch.stack((home_grasp.sum(),
                        (home_grasp & (info["pad_max_distance"] <= .06)).sum(),
                        (home_grasp & info["pinch_contact"]).sum()))
                    home_clearance = torch.maximum(home_clearance,
                        (info["grasp_clearance"] * home_grasp).amax())
                    table_steps += info["table_supported"].sum()
                    blocked_steps += info["blocked_pinch"].sum()
                    peak_force = torch.maximum(peak_force, info["table_peak_n"].amax())
                env.reset_done(done)
                observation = torch.where(done[:, None], env.initial_obs, next_obs)
                episode_return.masked_fill_(done, 0)
                episode_length.masked_fill_(done, 0)
                episode_grasped &= ~done

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            rollout_seconds = perf_counter() - start
            # 在同一个策略下采完整批数据后才开始更新。下一轮会用更新后的网络重新采样。
            batch = buffer.make_batch(gamma=gamma, gae_lambda=0.95, device=device)
            # 更新前统计，确保无噪声策略与本批实采动作来自同一个版本的网络。
            metrics = saturation_metrics(model, batch) if args.unified else {}
            metrics.update(update_ppo(model, optimizer, batch, config))
            buffer.clear()
            total_steps = start_steps + local_update * samples_per_update
            count = completed.item()
            metrics.update(
                update=update, total_steps=total_steps, completed_episodes=count, num_envs=args.num_envs,
                rollout_steps_per_env=args.rollout_steps, rollout_steps_per_second=samples_per_update / rollout_seconds,
                train_steps_per_second=samples_per_update / (perf_counter() - start),
            )
            for key, total in zip(episode_metrics, totals.tolist()):
                metrics[f"mean_episode_{key}"] = total / count if count else None
            if args.unified:
                # V22 统计当前难度的全部副本，旧版只用标准起点决定升级。
                stat_prefix = "current_" if args.pick_lift else "home_"
                steps, near, pinch = home_stats.tolist()
                metrics[stat_prefix + "both_pads_near_rate"] = near / steps if steps else None
                metrics[stat_prefix + "pinch_step_rate"] = pinch / steps if steps else None
                metrics[stat_prefix + "best_clearance_mm"] = 1000 * home_clearance.item() if steps else None
                metrics["table_support_rate"] = table_steps.item() / samples_per_update
                metrics["blocked_pinch_steps"] = int(blocked_steps.item())
                metrics["table_peak_n"] = peak_force.item()
                course = env.course
                level = course.level
                metrics["reward_version"] = env.reward_version
                metrics["training_version"] = training_version
                metrics["learning_rate"] = args.learning_rate
                metrics["exploration"] = exploration
                metrics["gamma"] = gamma
                metrics["hand_std"] = model.log_std[6:].detach().exp().tolist()
                metrics["xyz_std"] = model.log_std[:3].detach().exp().tolist()
                metrics["course_level"] = level
                metrics["course_goal"] = course.NAMES[level]
                metrics["home_reset_probability"] = course.home_fraction
                # 抬升课程所有环境都练当前起点，最后一列始终是完整成功数。
                home = (by_start.sum(0) if args.pick_lift else by_start[0]).tolist()
                passed_count = home[3 if args.pick_lift else level + 1]
                if args.forward_lift:
                    passed_count = stage_passes.item()
                metrics[stat_prefix + "goal_rate"] = passed_count / home[0] if home[0] else None
                # 独立测试会复位全部副本，间隔至少覆盖一个完整回合，远距离起点也能练完。
                evaluate = False
                if args.fine_lift or args.forward_lift:
                    interval = max(8, math.ceil((env.max_steps + course.EXTRA[level]) / args.rollout_steps))
                    if args.forward_lift:
                        interval = max(interval,args.eval_every)
                    if args.carry_place and args.eval_every:
                        interval = args.eval_every
                    evaluate = local_update - last_evaluation >= interval or local_update == args.updates
                    if evaluate:
                        last_evaluation = local_update
                if args.fine_lift or args.forward_lift:
                    promote = False
                    if evaluate:
                        result = env.evaluate_lift(model)
                        metrics["evaluation"] = result
                        if args.forward_lift:
                            if args.carry_place:
                                # 先保存被拒绝的候选供诊断，再恢复策略和优化器。
                                if result["lift_rate"] < guard.peak - .10:
                                    torch.save(model.state_dict(), run_dir / f"rejected_{update:04d}.weights")
                                rollback = guard.check(model, optimizer, result, update)
                                metrics["rollback"] = rollback
                                metrics["protected_update"] = guard.update
                                if rollback:
                                    metrics["rejected_evaluation"] = result
                                    result = env.evaluate_lift(model)
                                    metrics["evaluation"] = result
                                    print("已回滚到", guard.update, result, flush=True)
                            promote = course.advance(result["current_rate"])
                        else:
                            promote = course.advance(result["close_rate"], result["current_rate"])
                        print(f"独立回放 {course.NAMES[level]} {result}", flush=True)
                elif args.pick_lift:
                    promote = False
                    if voted.all().item():
                        promote = course.update(args.num_envs, votes.sum().item())
                        metrics["balanced_lift_rate"] = votes.float().mean().item()
                        voted.zero_()
                        votes.zero_()
                else:
                    promote = course.update(home[0], passed_count)
                if promote or evaluate:
                    # PPO 已经完成本批更新。切换后清空未结束的旧回合，网络与优化器继续使用。
                    env.reset_done(torch.ones_like(episode_grasped))
                    observation = env.initial_obs.clone()
                    history = xyz_history(observation)
                    episode_return.zero_()
                    episode_length.zero_()
                    episode_grasped.zero_()
                    if args.carry_place and local_update < args.updates:
                        observation, history = stagger(env, model)
                        episode_grasped.copy_(env.lifted)
                    if promote:
                        print(f"当前起点达标，下一批进入 {course.NAMES[course.level]}。", flush=True)
                metrics["next_goal"] = course.NAMES[course.level]
                metrics["course_attempts"] = course.attempts
                metrics["course_passes"] = course.passes
            elif env.self_curriculum:
                metrics["home_reset_probability"] = float(1 - (
                    .55 * env.visits[0] + .15 * (env.visits[1] & ~env.visits[0])
                ).float().mean())
            elif env.align_only or env.full_task:
                metrics["home_reset_probability"] = 1.0
            elif env.approach_lift:
                metrics["home_reset_probability"] = .55 if env.curriculum else 1.0
            else:
                metrics["home_reset_probability"] = 0.0 if env.lift_only else env.home_fraction
            metrics["by_start"] = {}
            for name, (episodes, held, lifted, success) in zip(STARTS, by_start.tolist()):
                # held 组起点自带接触，稳定保持与自主抓住分别记录。
                metrics["by_start"][name] = {
                    "episodes": int(episodes),
                    "stable_contact_rate": held / episodes if episodes else None,
                    "lift_rate": lifted / episodes if episodes and name != "lifted" else None,
                    "success_rate": success / episodes if episodes else None,
                }
            # 汇总夹持率排除预夹持组，避免把课程初始化的接触误报为自主抓取。
            free_count, free_grasps = by_start[:len(STARTS) if args.pick_lift else 3, :2].sum(dim=0).tolist()
            metrics["mean_episode_grasped"] = free_grasps / free_count if free_count else None
            # 预抬升组天然满足高度要求，只统计其他起点的自主抬升率。
            lift_count, lifts = by_start[:len(STARTS) if args.pick_lift else STARTS.index("lifted"), [0, 2]].sum(dim=0).tolist()
            metrics["mean_episode_lifted"] = lifts / lift_count if lift_count else None
            metrics["phase_steps"] = dict(zip(("grasp", "lift") if args.pick_lift else env.course.NAMES if args.unified else PHASES, phase_steps.tolist()))
            metrics["reward_sums"] = dict(zip(reward_sums, torch.stack(list(reward_sums.values())).tolist()))
            line = json.dumps(metrics)
            log.write(line + "\n")
            print(line, flush=True)

            if local_update % args.save_every == 0 or local_update == args.updates or "evaluation" in metrics:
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
                    "training_version": training_version,
                    "gamma": gamma,
                    "controller_version": env.controller_version if args.unified else None,
                    "learning_rate": args.learning_rate,
                    "mean_penalty_coef": config.mean_penalty_coef,
                    "mean_limit": config.mean_limit,
                    "target_kl": config.target_kl,
                    "rollout_steps": args.rollout_steps,
                    "minibatch_size": config.minibatch_size,
                    "exploration": exploration,
                    "num_envs": args.num_envs,
                    "curriculum": env.curriculum,
                    "unified": args.unified,
                    "pick_lift": args.pick_lift,
                    "fine_lift": args.fine_lift,
                    "forward_lift": args.forward_lift,
                    "evaluation": metrics.get("evaluation"),
                    "evaluated_start": metrics.get("course_goal"),
                    "policy_version": env.policy_version if args.unified else None,
                    "course": env.course_state() if args.unified else None,
                    "reward_version": env.reward_version if args.unified else 7 if env.simple_lift_reward else (
                        6 if env.approach_lift else (5 if env.lift_only else (4 if env.top_grasp else 3))
                    ),
                    "grasp_plan": args.grasp_plan,
                    "lift_only": env.lift_only,
                    "approach_lift": env.approach_lift,
                    "simple_lift_reward": env.simple_lift_reward,
                    "align_only": env.align_only,
                    "full_task": env.full_task,
                    "self_curriculum": env.self_curriculum,
                }, temporary)
                temporary.replace(checkpoint)
                if "evaluation" in metrics:
                    # 优先保留复习组达标的策略，再比较新起点表现。相对链接不重复占用模型空间。
                    result = metrics["evaluation"]
                    name = metrics["course_goal"]
                    if args.carry_place:
                        score = (result["place_rate"],result["over_rate"],result["lift_rate"],result["grasp_rate"])
                    elif args.forward_lift:
                        score = (result["current_rate"],result["lift_rate"],-result["table_rate"],-result["final_gap_mm"])
                    else:
                        score = (result["close_rate"] >= .80, result["current_rate"], result["close_rate"])
                    if name not in best_by_start or score > best_by_start[name]:
                        best_by_start[name] = score
                        link = run_dir / f"best_{name}.pt"
                        temporary.symlink_to(checkpoint.name)
                        temporary.replace(link)
                print(f"已保存检查点 {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
