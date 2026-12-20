"""V28 抓取抬升的逐步计分。实际训练和离线重放共享此文件，无需启动 Kit 即可单测。"""
import torch
from rlpick.envs.curriculum import GAMMA, opposing_contact
from rlpick.envs.lift_course import lift_counts


def geometry(palm, cube, pads, reference):
    """掌心相对位置和两侧指腹的误差，单位米。仅用于计分，不生成动作。"""
    gap = (palm - cube - reference).norm(dim=-1)
    # 方块半边 24 mm。张手时拇指和普通指应分居两侧，允许普通指互换。
    delta = pads - cube[:, None]
    x, y, z = delta.unbind(-1)
    # 在方块面宽内不指定唯一落点。y 方向偏离两侧，或指尖悬在上方，均增大误差。
    transverse = (x.abs() - .024).relu().square() + z.square()
    thumb = (transverse[:,1] + (y[:,1] - .045).square()).sqrt()
    others = (transverse + (y + .045).square()).sqrt()[:, (0,2,3)].amin(1)
    return gap, torch.maximum(thumb, others)


def legacy_closeness(gap, pair):
    # 平滑距离函数在 10 cm 外仍有梯度。每个值在 0 到 1 之间。
    return torch.stack((.06 / (.06 + gap), .04 / (.04 + pair)), dim=1)


def _distance_progress(distance, start, old_scale):
    """重分配原来的接近分数。start 是实测 home 误差，old_scale 是 V24 的距离常数，单位米。"""
    # 先把距离换算成相对于 home 的比例。线性部分让精细对准仍有收益，
    # 二次项使同样靠近 1 mm 时，离目标越远，获得的进度越多。
    x = distance / start
    # 超出 home 距离后用切线延伸，防止远离时二次项产生过大的惩罚。
    cost = .7 * x + .3 * (x.square() - (x - 1.).relu().square())
    # 零误差和标准起点的进度值与旧版一致，保持整段接近的分值预算。
    return 1. - cost * (start / (start + old_scale))


def closeness(gap, pair):
    """标准姿态测得掌心和指位误差分别约为 267 和 354 mm。"""
    return torch.stack((_distance_progress(gap, .267, .06),
                        _distance_progress(pair, .354, .04)), dim=1)


# 在第 31 轮的 25 条撑桌轨迹上比较多个上限，取能让全部轨迹折扣收益低于零的最小候选。
MAX_SUPPORT_COST = .010


def sustained_support(force, previous):
    """返回非负的实际扣分和更新后的撑桌计时。force 为每个环境本步的手桌接触力，单位 N。"""
    # 30 Hz 控制。首次触桌的前三步免费，离桌每步消退两格，防止短暂松开就重置全部记录。
    duration = torch.where(force >= 5., previous + 1., previous - 2.).clamp(0., 12.)
    ramp = ((duration - 3.) / 9.).clamp(0., 1.)
    # 轻触不扣分，50 N 及以上达到力系数上限。即使长时间重压，单步最多扣 0.01。
    intensity = ((force - 5.) / 45.).clamp(0., 1.)
    return MAX_SUPPORT_COST * ramp * intensity, duration


class Score:
    """每个并行副本各自计时、保存上一帧进度。复位只清空指定行。"""
    def __init__(self, n, device, *, legacy=False, legacy_table=False, direct_lift=True, penalty_scale=.5):
        self.penalty_scale = penalty_scale
        self.direct_lift = direct_lift and not (legacy or legacy_table)
        self.legacy_table = legacy or legacy_table
        self.progress = legacy_closeness if legacy else closeness
        self.zero = torch.zeros(n, device=device)
        self.previous = self.zero.new_zeros((n, 4))
        self.initial = torch.zeros_like(self.previous)
        self.base = self.zero.new_zeros((n, 3))
        self.history = self.zero.new_zeros((n, 2))
        self.hold = self.zero.long()
        self.air = self.zero.long()
        self.ready = self.zero.long()
        self.last_action = self.zero.new_zeros((n,15))
        self.first = self.zero.bool()
        self.worst_push = self.zero.clone()
        self.table_state = self.zero.clone()

    def reset(self, rows, cube, gap, pair):
        self.first[rows] = True
        self.base[rows] = cube
        self.initial[rows,:2] = self.progress(gap, pair)
        self.previous[rows] = self.initial[rows]
        self.history[rows] = self.worst_push[rows] = self.table_state[rows] = 0.
        self.hold[rows] = self.air[rows] = self.ready[rows] = 0

    def step(self, gap, pair, cube, h, forces, table, action):
        # 对捏和连续净空仅用于严格成功判定和诊断，V27 的高度分不要求接触。
        contact = opposing_contact(forces.norm(dim=-1), forces) & (table < 5.)
        self.hold, self.air, passed = lift_counts(contact, h, self.hold, self.air)
        height = h.clamp(0.,.1) * contact
        verified = torch.minimum(height, self.history.amin(1))
        self.history = torch.stack((self.history[:,1], height), 1)
        xy = (cube[:,:2]-self.base[:,:2]).norm(dim=1)
        aligned = (gap < .010) & (pair < .020) & (table < 5.) & (xy < .015)
        self.ready = torch.where(aligned, self.ready + 1, 0)
        # V27 直接计算方块中心比本回合起点升高了多少。上限 10 cm，下降时收回进度。
        rise = (cube[:,2] - self.base[:,2]).clamp(0., .10)
        lift_progress = rise if self.direct_lift else verified
        now = torch.cat((self.progress(gap,pair), (self.hold/15.).clamp_max(1.)[:,None],
                         (lift_progress/.1)[:,None]), dim=1)
        # 相对初始状态做折扣差分，静止为零。折扣累计值只与终点和时间有关。
        change = GAMMA*(now-self.initial) - (self.previous-self.initial)
        self.previous = now
        # 只扣一次历史最坏程度的增量。给正常夹持过程的微小滑动留余量。
        displacement = ((xy-.015)/.035).clamp(0.,1.) * (h < .003) * ~contact
        push = (displacement - self.worst_push).relu()
        self.worst_push += push
        if self.legacy_table:
            # 仅为 V24/V25 历史模型复算当时的峰值增量惩罚。
            peak = ((table-5.)/45.).clamp(0.,1.)
            hit = (peak-self.table_state).relu()
            self.table_state += hit
        else:
            # 新训练只按持续接触扣分。抵消历史共用权重，避免实际扣分被再乘二。
            cost, self.table_state = sustained_support(table, self.table_state)
            hit = cost / WEIGHTS["collision"]
        fail = cube[:,2] < -.04
        # 只处罚剧烈的单步指令跳变。复位第一步没有可比的前一动作。
        jerk = ((action-self.last_action).abs().amax(1)-.8).relu() * ~self.first
        self.last_action.copy_(action)
        self.first.zero_()
        features = dict(reach=change[:,0], fingers=change[:,1], grip=change[:,2], lift=change[:,3],
                        success=passed.float(), push=-push, collision=-hit, fall=-fail.float(), jerk=-jerk)
        # 相对 V26，V27 惩罚系数为 0.5，V28 为 0.25。正奖励、成功条件均不变。
        if self.direct_lift:
            for key in ("push","collision","fall","jerk"):
                features[key] = self.penalty_scale * features[key]
        return features, passed, fail, contact, verified


WEIGHTS = dict(reach=2., fingers=1., grip=2., lift=6., success=8., push=1., collision=2., fall=2., jerk=.02)


def weighted(features, weights=WEIGHTS):
    return {key: value*weights[key] for key,value in features.items()}


class ForwardCourse:
    """所有课程均从标准姿态出发，只有考核目标发生变化。"""
    NAMES = ("approach", "grasp", "lift")
    # 延续原 home 的接近预算。默认基础时长 180 步，加 192 步。
    EXTRA = (192, 192, 192)
    REQUIRED = (.8, .6, .6)
    home_fraction = 1.

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.level = 0
        self.attempts = self.passes = 0

    def sample(self, rows):
        # 无论整批开始还是部分副本复位，唯一可用的快照都是 home。
        return torch.zeros_like(rows)

    def advance(self, rate):
        if self.enabled and self.level < len(self.NAMES) - 1 and rate >= self.REQUIRED[self.level]:
            self.level += 1
            return True
        return False


def achievements(score, passed, failed):
    """只在终止帧读取。避免路过目标、短暂抓住又掉落被计作掌握能力。"""
    grip = (score.hold >= 15) & ~failed
    ready = (score.ready >= 6) & ~failed
    # 高阶能力覆盖低阶能力，鼓励提前学会完整动作。
    return torch.stack((ready | grip | passed, grip | passed, passed),1)


def finger_record_progress(best, pads, cube):
    """四根手指分别刷新最近距离。每根指腹每首次靠近 1 cm 得 0.01 分。"""
    # 先按 XYZ 求每根指腹到方块中心的距离，再逐指比较纪录，最后才求和。
    distance = (pads - cube[:, None, :]).norm(dim=-1)
    updated = torch.minimum(best, distance)
    return (best - updated).sum(dim=1), updated


def enclosure(gap, pads, cube, hold):
    """V31 同一时刻的协同包围程度。只使用实测位置，不向控制器写入任何动作。"""
    # 掌心误差 10 cm 以外关闭，3 cm 以内全开。夹持满 15 步后交给夹持、抬升项。
    gate = ((.10 - gap) / .07).clamp(0., 1.)
    relative = pads - cube[:, None, :]
    distances = relative.norm(dim=-1)
    unit = relative / distances.clamp_min(1e-6).unsqueeze(-1)
    # 传感器顺序为食指、拇指、中指、无名指。每个普通指都与拇指配对。
    cosine = (unit[:, 1:2] * unit[:, (0, 2, 3)]).sum(-1).clamp(-1., 1.)
    separation = distances[:, 1:2] + distances[:, (0, 2, 3)]
    # 角度越接近 180 度越好，同时要求两指都靠近方块。距离衰减尺度为 10 cm。
    pairs = torch.exp(-separation / .10) * (1. - cosine) * .5
    potential = gate * pairs.mean(1) * (1. - hold.float() / 15.).clamp_min(0.)
    return potential, gate


def posture_cost(q, neutral, gate):
    """远处按实际手指关节偏离自然手形的均方误差轻扣，近处放开。"""
    deviation = ((q - neutral) / 1.5).square().clamp_max(1.).mean(1)
    return .001 * (1. - gate) * deviation
