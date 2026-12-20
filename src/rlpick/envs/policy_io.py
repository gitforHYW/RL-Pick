"""统一抓放策略的输入和手形控制。这里只依赖 PyTorch，便于单独验证。"""

import torch

# 策略接口版本与奖励版本独立。v4 使用手臂 6 维 + 手部 9 维。
POLICY_VERSION = 4
HAND_DIM = 9
ACTION_DIM = 6 + HAND_DIM
OBS_DIM = 80
FORWARD_OBS_DIM = OBS_DIM + 4 * 3  # V28 每根手指增加 XYZ 三个有符号分量。


def relative_pad_positions(pads, cube):
    """指腹中心减方块中心，方向与世界坐标轴一致，10 cm 对应 1 个网络输入单位。"""
    # cube[:, None, :] 把 [N,3] 变成 [N,1,3]，广播后每根手指只减去本环境的方块位置。
    # flatten(1) 保留批次，按食指、拇指、中指、无名指的顺序展开为 [N,12]。
    return ((pads - cube[:, None, :]) / .1).flatten(1)

# 每四列依次对应食指、中指、无名指、拇指的 joint_0～3。角度单位为弧度。
# 普通手指侧摆固定在零位，因此第 0、4、8 列的通道编号只是占位。
# 近端单独控制 joint_1，远端用同一动作按固定比例联动 joint_2、joint_3。
# 拇指前两个关节协同对掌，joint_2 与 joint_3 分开屈曲。
JOINT_CHANNELS = (0,0,1,1, 2,2,3,3, 4,4,5,5, 8,8,6,7)
# 负动作端与正动作端的关节角。拇指对掌时第二关节向负方向转动。
ANGLE_MINUS = (0.,0.,-.20,-.14) * 3 + (.32, 0., -.20, -.27)
ANGLE_PLUS = (0.,1.72,1.60,1.12) * 3 + (1.50, -.33, 1.60, 1.60)


def finger_angles(action, previous, channels, minus, plus):
    """把九路绝对动作转换为 16 个角度目标。previous 是上次下发的角度目标。"""
    # index_select 沿列展开通道。相同编号共享一个动作，转角范围可以不同。
    fraction = (action.index_select(1, channels).clamp(-1., 1.) + 1.) * .5
    desired = torch.lerp(minus, plus, fraction)
    # 每个关节每步最多移动 0.12 rad，父类在写入 PhysX 前再检查 USD 的实际限位。
    return previous + (desired - previous).clamp(-.12, .12)


def joint_observation(*, arm_q, arm_dq, hand_q, hand_dq, palm_wxyz, cube_delta, cube_wxyz,
                      velocity, clearance, last_action, release_delta, phase_code):
    """v4 的 80 维输入。策略读取实际关节状态，接触力和指腹位置只用于环境计分。"""
    return torch.cat((
        (arm_q / torch.pi).clamp(-1., 1.), torch.tanh(arm_dq / 3.),    # 0:12
        (hand_q / torch.pi).clamp(-1., 1.), torch.tanh(hand_dq / 5.),  # 12:44
        palm_wxyz, (cube_delta / .30).clamp(-2., 2.), cube_wxyz,       # 44:55
        torch.tanh(velocity / .5), (clearance[:, None] / .10).clamp(-2., 2.),  # 55:59
        last_action, (release_delta / .30).clamp(-2., 2.), phase_code, # 59:80
    ), dim=1)


# 以下函数仅供旧版检查点回放。v3 使用六维手形，v2 只有一个手形通道。
# FINGER_JOINTS 顺序是食、中、无名、拇，每指 0～3。各列取哪个手形通道由下面的表决定。
# 通道 0～3 控制四指屈曲，4 控制拇指对掌，5 控制食指侧摆。
# 中指和无名指的 0 号侧摆关节三个锚点均为零，始终保持中立。
HAND_CHANNELS = (5, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 3, 3)
INDEX_SPREAD = .35  # 食指侧摆范围 ±0.35 rad，小于 USD 的 ±0.558 rad。


def hand_anchors(neutral, opened, closed):
    """生成三个 16 关节插值端点，不修改原始配置和旧策略的复位姿态。"""
    low, mid, high = neutral.clone(), opened.clone(), closed.clone()
    # 侧摆独立用线性映射。这样从负到正始终沿同一个方向运动。
    low[0], mid[0], high[0] = -INDEX_SPREAD, 0., INDEX_SPREAD
    # 原始捏合姿态中这两指不动。给它们各自设置屈曲上限，单位为弧度。
    for base in (4, 8):
        high[base + 1:base + 4] = high.new_tensor([1.25, 1.30, .95])
    return low, mid, high


def hand_angles(target, channels, anchors):
    """用 GPU 索引把六维协同控制量展开为 16 个目标角度。0.5 对应中间锚点。"""
    low, mid, high = anchors
    weights = 2 * target.index_select(1, channels)
    first = torch.lerp(low, mid, weights.clamp(max=1.))
    return torch.lerp(first, high, (weights - 1.).clamp(min=0.))


def initial_hand(grip, index_angle):
    """复位时由实际预设角度反算侧摆通道，其余五路沿用自然或预备状态。"""
    target = grip[:, None].expand(-1, 6).clone()
    target[:, 5] = .5 + index_angle / (2 * INDEX_SPREAD)
    return target


def hand_released(target):
    """两根捏合指都退回张开区域。环境另外检查接触力与方块状态。"""
    return (target[:, 0] <= .575) & (target[:, 3] <= .575)


def absolute_grip(current, action):
    """将各通道动作映射成绝对目标，再限制每个控制周期的最大变化。"""
    # 各路 -1、0、+1 分别请求低、中、高锚点。
    goal = (action.clamp(-1., 1.) + 1.) * .5
    # 保留原有 30 Hz 下每步最多变化 0.08 的保护，避免一帧跳到完全闭合。
    return current + (goal - current).clamp(-.08, .08)


def normalized_observation(*, arm_q, arm_dq, palm_wxyz, grip, pad_delta, velocity,
                           clearance, finger_force, table_peak, last_action, phase_code, release_delta):
    """按固定物理尺度缩放。每行对应一个环境，所有距离和速度均使用 SI 单位。"""
    # [:, None] 把每个环境的一个标量变成一列，以便沿 dim=1 拼接。
    # 天然有界的四元数、动作和阶段编码保持原值。其余连续量限制异常值的影响。
    return torch.cat((
        (arm_q / torch.pi).clamp(-1., 1.),           # 0:6  机械臂角度，弧度
        torch.tanh(arm_dq / 3.),                     # 6:12 角速度，参考 3 rad/s
        palm_wxyz,                                   # 12:16 手掌姿态
        grip.reshape(grip.shape[0], -1),             # 16:22 六路限速后的指令，兼容 v2 单列
        (pad_delta / .30).clamp(-2., 2.),            # 22:28 方块减两指指腹，参考 30 cm
        torch.tanh(velocity / .5),                   # 28:31 方块线速度，参考 0.5 m/s
        (clearance[:, None] / .10).clamp(-2., 2.),   # 31 方块最低点相对桌面高度
        torch.tanh(finger_force / 5.),               # 32:34 两指与方块的接触力，参考 5 N
        torch.tanh(table_peak[:, None] / 5.),        # 34 手与桌板的峰值接触力
        last_action,                                 # 35:47 上一步十二维策略动作
        phase_code,                                  # 47:50 抓取、抬升、放置
        (release_delta / .30).clamp(-2., 2.),        # 50:53 释放目标减方块中心
    ), dim=1)


def absolute_finger_targets(action, previous, channels, neutral, minus, plus):
    """V29 九路绝对动作映射到十六个关节目标，所有关节角单位均为弧度。"""
    # 按已有联动关系展开动作。正负方向分别插值，兼容拇指对掌时反向转动的关节。
    u = action.index_select(1, channels).clamp(-1., 1.)
    endpoint = torch.where(u >= 0., plus, minus)
    desired = torch.lerp(neutral, endpoint, u.abs())
    # 一阶低通每步消除 20% 剩余误差，并保留每步 0.12 rad 的速度限制。
    # 常量输入收敛到固定目标，零输入逐渐回到自然手形。
    return previous + (.2 * (desired - previous)).clamp(-.12, .12)


def remap_grasp_channels(hand):
    """V30 只放大食指近端（0）和拇指对掌（8）的正向动作，输入为 tanh 后的九维指令。"""
    # 0.35 对应 V29 诊断中的 0.95 和 0.90。折点之后保留精调区间，直到 +1。
    # 负向指令和零点保持原值，机器人可以随时伸手或松开。没有读取物体位置。
    result = hand.clone()
    for channel, bend in ((0, .95), (8, .90)):
        u = hand[:, channel]
        positive = torch.where(u < .35, u * (bend / .35),
                               bend + (u - .35) * ((1. - bend) / .65))
        result[:, channel] = torch.where(u > 0., positive, u)
    return result
