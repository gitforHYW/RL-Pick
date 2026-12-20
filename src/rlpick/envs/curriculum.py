"""三关共用一个 PPO。课程决定这一轮练到哪一步，物理接触决定当前执行哪一步。"""

import torch


REWARD_VERSION = 17
# V21 让 300 步后得到的奖励保留约 41% 的权重。旧任务仍在训练入口使用 0.99。
GAMMA = .997


class Curriculum:
    NAMES = ("grasp", "lift", "place")
    HOLD_STEPS = 15  # 控制频率 30 Hz，连续半秒才算抓稳。
    CLEARANCE = .01  # 方块最低点离桌 1 cm。
    AIR_STEPS = 3  # 在连续夹持的最后至少 0.1 秒里满足净空要求。
    HEIGHT = .10
    WINDOW = 100
    PASS_RATE = .60

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.level = 0 if enabled else 2
        self.attempts = self.passes = 0

    @property
    def home_fraction(self):
        return .70 if self.enabled and self.level == 0 else 1.

    def sample(self, rows):
        # 只在抓取课中允许从较近的张手姿势练习。回放始终从标准姿态开始。
        return (torch.rand(rows.shape, device=rows.device) >= self.home_fraction).long()

    def update(self, home_episodes, home_passes):
        """每个 PPO 批次结束时累计标准起点成绩。返回本次是否升级。"""
        if not self.enabled or self.level == 2:
            return False
        self.attempts += int(home_episodes)
        self.passes += int(home_passes)
        if self.attempts < self.WINDOW:
            return False
        passed = self.passes >= self.attempts * self.PASS_RATE
        self.attempts = self.passes = 0
        if passed:
            self.level += 1
        return passed


def incremental_grip(target, action):
    """0 是自然手形，0.5 是张手预备，1 是完全捏合。零增量保持指令。"""
    return (target + .08 * action).clamp(0., 1.)


def record_progress(distance, best):
    """距离以米计。每个环境、每根手指独立记最小值，退回旧位置不给分。"""
    new_best = torch.minimum(distance, best)
    return best - new_best, new_best


def grasp_progress(contact_steps, air_steps, clearance):
    """严格验收与探索奖励分开。接触和净空的计时都要求连续。"""
    airborne = (contact_steps > 0) & (clearance >= Curriculum.CLEARANCE)
    air_steps = torch.where(airborne, air_steps + 1, 0)
    verified = (contact_steps >= Curriculum.HOLD_STEPS) & (air_steps >= Curriculum.AIR_STEPS)
    return air_steps, verified


def opposing_contact(force, vectors):
    """传感器顺序为食指、拇指、中指、无名指。三根普通手指任意一根与拇指相向即可。"""
    # 每根手指和拇指分别计算夹角余弦。拇指自身的余弦是 +1，不会被选中。
    dot = (vectors * vectors[:, 1:2]).sum(dim=2)
    cosine = dot / (force * force[:, 1:2]).clamp_min(1e-8)
    return (force[:, 1] > .05) & ((force > .05) & (cosine <= -.70)).any(dim=1)


def reach_reward(palm, cube, pair_distance):
    """每步按当前位置给正分，无需保存前一帧。距离均以米为单位。"""
    # norm(dim=1) 对每个环境的 XYZ 求欧氏距离。掌心进入 14 cm 后不再鼓励下压。
    palm_gap = ((palm - cube).norm(dim=1) - .14).clamp_min(0.)
    # 保留 V16 的距离定义，近处主要靠拇指和最近普通指继续接近方块。
    distance = .35 * palm_gap + .65 * pair_distance
    # torch.exp 逐元素计算自然指数。距离越小奖励越高，每步最多 0.01 分。
    return .01 * torch.exp(-10. * distance)


def pad_pair(pads, cube):
    """先取最近的普通手指，再与拇指组成一对。第二个返回值用于统计两指都靠近的比例。"""
    distances = (pads - cube[:, None]).norm(dim=2)
    other = distances[:, (0, 2, 3)].amin(dim=1)
    thumb = distances[:, 1]
    return (thumb + other) * .5, torch.maximum(thumb, other)


def lost_event(armed, contact_steps, lost_steps):
    """夹持满五步才开始检查松手。连续丢失三步触发一次，重新抓稳后才重新计罚。"""
    armed = armed | (contact_steps >= 5)
    lost = armed & (lost_steps >= 3)
    return lost, armed & ~lost


def clearance_record(clearance, contact, history, best):
    """三步都在夹持时才记最低净空。历史两列存前两步，断开接触就把当步记为零。"""
    current = torch.where(contact, clearance.clamp(0., Curriculum.CLEARANCE), 0.)
    sustained = torch.minimum(current, history.amin(dim=1))
    # 过滤贴桌时的亚毫米抖动。超过阈值时从零计分，因此 1 mm 仍对应 0.5 分。
    sustained = torch.where(sustained >= .00025, sustained, 0.)
    gain = (sustained - best).clamp_min(0.)
    return gain, torch.stack((history[:, 1], current), dim=1)


def release_event(was_touching, touching, lost_steps, rewarded, offset, extent, half_xy, rim_z):
    """仅在刚脱手且最近有有效夹持时检查释放位置。飞过盒口、静止在盒底都不能补领奖励。"""
    inside = (offset[:, :2].abs() + extent[:, :2] < half_xy).all(dim=1)
    above_rim = offset[:, 2] - extent[:, 2] - rim_z
    return (was_touching & ~touching & (lost_steps <= 3) & ~rewarded & inside
            & (above_rim >= 0.) & (above_rim <= .05))


def stage_rewards(*, phase, reach_reward, hold_gain, clearance_gain, lift_gain, lost, contact,
                  carry_gain, released, caught, raised, placed, failed, arm_dq, finger_dq):
    """V17 的 reach_reward 已包含权重。其他进度按米或步计算。"""
    grasp = phase == 0
    lift = phase == 1
    place = phase == 2
    # 速度用 rad/s，手指的惩罚系数只有机械臂的十分之一。
    speed_cost = .00015 * arm_dq.abs().sum(1) + .000015 * finger_dq.abs().sum(1)
    return {
        "reach": reach_reward * grasp,
        "pinch": .05 * hold_gain * grasp,
        "early_release": -.5 * lost * grasp,
        "height": 500. * clearance_gain * grasp + 50. * lift_gain * lift,
        "grasp_bonus": 5. * caught,
        "lift_bonus": 10. * raised,
        "transport": 30. * carry_gain * place * contact,
        "release_bonus": 3. * released * place,
        "place_bonus": 20. * placed,
        "velocity": -speed_cost,
        "failure": -5. * failed,
    }


def pad_errors(pads, cube):
    """每行依次为方块中心减食指指腹 XYZ、方块中心减拇指指腹 XYZ，单位米。"""
    # cube[:, None, :] 把 [环境数, 3] 变成 [环境数, 1, 3]，广播到两根手指。
    # flatten(1) 保留环境维，把后面的 [2, 3] 合并成 6 列。
    return (cube[:, None, :] - pads).flatten(1)


def table_contact(peak_newtons, previous_steps):
    """按每个环境的连续撑桌时间调整扣分，返回奖励、撑桌标志和更新后的步数。"""
    # 每个控制步取四个物理子步中的峰值。低于 5 N 时立即清零连续计数。
    supported = peak_newtons >= 5.
    steps = torch.where(supported, previous_steps + 1, 0)
    severity = ((peak_newtons - 2.) / 48.).clamp(0., 1.)
    # 前 5 步上限 0.003，第 6 到 15 步线性加重，之后上限保持 0.03。
    ramp = ((steps - 5) / 10.).clamp(0., 1.)
    return -(.003 + .027 * ramp) * severity, supported, steps
