"""张手接近的轨迹教师与策略交接判定。"""

import torch
from torch import nn


# 两个策略仍通过同一个七维环境动作接口控制机器人。
APPROACH_STEPS = 260
LIFT_STEPS = 150
EPISODE_STEPS = APPROACH_STEPS + LIFT_STEPS
HOLD_STEPS = 5
# 原观测向量末尾依次为抬升标志、静止进度、剩余时间和四维阶段。
REMAINING_INDEX = -5


def approach_network():
    """接近策略只输出动作。它不需要估计上一轮 PPO 的状态价值。"""
    return nn.Sequential(nn.Linear(83, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
                         nn.Linear(128, 7), nn.Tanh())


def teacher_action(env, step):
    """用已验证路点生成同一逆运动学控制接口下的监督标签。"""
    # 第一个转向路点离桌面较远。之后逐步下降，最后在抓取路点停稳。
    schedule = (("home", 0), ("carry_start", 105), ("pregrasp", 128),
                ("approach_mid", 157), ("approach_low", 181), ("grasp", 205))
    name, _ = schedule[-1]
    target = env.tensor(env.waypoints[name])
    for (start, first), (end, last) in zip(schedule, schedule[1:]):
        if step < last:
            target = torch.lerp(env.tensor(env.waypoints[start]), env.tensor(env.waypoints[end]),
                                (step + 1 - first) / (last - first))
            break
    # 高处开始准备张手。动作 -1 对应自然手形，0 对应张开的抓取手形。
    grip = min(0.0, max(-1.0, (step - 75) / 45 - 1.0))
    arm = arm_goal_action(env, target)
    return torch.cat((arm, torch.full_like(arm[:, :1], grip)), dim=1)


def arm_goal_action(env, target):
    """把关节参考转换为经过标准动作接口的有界增量。"""
    limits = env.limits[:, env.arm, :]
    target = target.clamp(limits[..., 0], limits[..., 1])
    delta = target - env.arm_goal
    # 环境用阻尼最小二乘将六维动作映射到关节增量。对同一映射再做最小二乘，
    # 求出最接近目标增量的动作标签。教师也受动作限幅和实际物理约束。
    jac = env.robot.get_jacobians()[:, env.palm - 1, :, env.arm] * env.ik_weight[:, None]
    transpose = jac.transpose(-1, -2)
    scale = torch.diag(env.action_scale * env.ik_weight)
    mapping = transpose @ torch.linalg.solve_ex(jac @ transpose + env.ik_damping, scale.expand_as(jac)).result
    mt = mapping.transpose(-1, -2)
    eye = torch.eye(6, device=env.device)
    arm = torch.linalg.solve_ex(mt @ mapping + 3e-8 * eye, mt @ delta.unsqueeze(-1)).result.squeeze(-1)
    return arm / arm.abs().amax(dim=1, keepdim=True).clamp(min=1)


def ready_to_grasp(env, state, initial_cube):
    """用实测姿态、手指关节和方块位置决定是否允许交接。"""
    distance = env._distance(state)
    dot = (state["palm_quat"] * env.reference).sum(dim=1).abs().clamp(max=1)
    angle = 2 * dot.acos()
    finger_error = (state["q"][:, env.fingers] - env.open).square().mean(dim=1).sqrt()
    cube_shift = (state["cube"] - initial_cube).norm(dim=1)
    return ((distance < .022) & (angle < .26) & (finger_error < .09)
            & (cube_shift < .012) & (state["dq"][:, env.arm].norm(dim=1) < .24)
            & (state["velocity"][:, :3].norm(dim=1) < .025))


@torch.no_grad()
def evaluate_approach(env, actor, lift_actor=None, *, emit=None):
    """独立从自然姿态回放。仅在测得连续对准后才启用冻结的抬升策略。"""
    obs = env.reset()
    # 方块的快照位置用手掌坐标加相对向量恢复，避免读到复位前缓存。
    initial_cube = obs[:, 44:47] + obs[:, 51:54]
    stable = torch.zeros_like(env.steps)
    handoff = torch.zeros_like(env.steps)
    success = torch.zeros_like(env.lifted)
    done = torch.zeros_like(success)
    peak = torch.zeros_like(env.best_lift)
    aligned_q = env.snapshots[0][2][:, env.arm]
    aligned_palm = env.snapshots[3][2, :, 44:47]
    for step in range(EPISODE_STEPS if lift_actor is not None else APPROACH_STEPS):
        lifting = handoff > 0
        lift_age = step - handoff + 1
        action = actor(obs)
        if lift_actor is not None and lifting.any():
            lift_obs = obs[lifting].clone()
            lift_obs[:, REMAINING_INDEX] = (1 - lift_age[lifting] / LIFT_STEPS).clamp(min=0)
            # 交接时重置上一动作这个观测，与原抬升回合的第一步一致。
            first = lift_age[lifting] == 0
            lift_obs[first, 69:76] = 0
            action[lifting] = lift_actor(lift_obs)
        action[done] = 0
        obs, _, terminated, truncated, info = env.step(action)
        state = env._state()
        ready = ready_to_grasp(env, state, initial_cube)
        position_error = (state["palm"] - aligned_palm).norm(dim=1)
        joint_error = (state["q"][:, env.arm] - aligned_q).abs().amax(dim=1)
        precise = ready & (position_error < .004) & (joint_error < .055)
        stable = torch.where(precise, stable + 1, 0)
        new_handoff = ~lifting & ~done & (stable >= HOLD_STEPS) & (step < APPROACH_STEPS)
        handoff[new_handoff] = step + 2
        # 距离门槛与训练用阶段提示分开。交接时明确给抬升策略原来的抓取阶段观测。
        obs[new_handoff, -4:] = env.tensor([0, 1, 0, 0])
        success |= ~done & lifting & info["success"]
        peak = torch.maximum(peak, torch.where(~done & lifting & info["grasped"],
                                             state["cube"][:, 2] - env.rest_height, 0))
        done |= terminated | truncated | (~lifting & ~new_handoff & (step + 1 >= APPROACH_STEPS))
        if lift_actor is None:
            done |= new_handoff
        else:
            done |= lifting & (lift_age + 1 >= LIFT_STEPS)
        if emit is not None:
            emit()
        if done.all():
            break
    return handoff, success, peak


@torch.no_grad()
def evaluate_ppo_pair(env, align_actor, lift_actor, approach_limit, *, emit=None):
    """从自然姿态执行两段 PPO。对准成功才交接，期间没有轨迹动作。"""
    obs = env.reset()
    handoff = torch.zeros_like(env.steps)
    hold = torch.zeros_like(env.steps)
    done = torch.zeros_like(env.lifted)
    success = torch.zeros_like(done)
    peak = torch.zeros_like(env.best_lift)
    for step in range(approach_limit + LIFT_STEPS):
        lifting = handoff > 0
        lift_age = step - handoff + 1
        approach_obs = obs.clone()
        approach_obs[:, REMAINING_INDEX] = (1 - env.steps / approach_limit).clamp(min=0)
        action = align_actor(approach_obs)
        if lifting.any():
            lift_obs = obs[lifting].clone()
            lift_obs[lift_age[lifting] == 0, 69:76] = 0
            lift_obs[:, -6] = (hold[lifting] * env.dt / .25).clamp(max=1)
            lift_obs[:, REMAINING_INDEX] = (1 - lift_age[lifting] / LIFT_STEPS).clamp(min=0)
            lift_obs[:, -4:] = 0
            lift_obs[:, -3] = ~env.lifted[lifting]
            lift_obs[:, -2] = env.lifted[lifting]
            action[lifting] = lift_actor(lift_obs)
        action[done] = 0
        obs, _, terminated, _, info = env.step(action)
        new_handoff = ~lifting & ~done & info["success"] & (step < approach_limit)
        handoff[new_handoff] = step + 2
        height = env._state()["cube"][:, 2] - env.rest_height
        peak = torch.maximum(peak, torch.where(~done & lifting & info["grasped"], height, 0))
        hold = torch.where(lifting & info["grasped"] & (height >= .10), hold + 1, 0)
        success |= ~done & (hold >= 3)
        done |= (~lifting & ~new_handoff & (terminated | (step + 1 >= approach_limit)))
        done |= lifting & (success | (lift_age + 1 >= LIFT_STEPS) | (height < -.06))
        if emit is not None:
            emit()
        if done.all():
            break
    return handoff, success, peak
