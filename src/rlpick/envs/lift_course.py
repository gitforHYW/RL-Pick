"""V22 只用抓取并抬起的成功率晋级。这里不导入 Isaac Sim，便于独立测试。"""

import torch


class LiftCourse:
    # 编号只决定复位位置。无论哪一关，成功都必须是实际夹住并抬起方块。
    NAMES = ("close", "short", "mid", "home")
    SPAN = (.001, .003, .006, .010)  # 方块相对标称位置的 XY 随机范围，米。
    HEIGHT = .10
    WINDOW = 128
    PASS_RATE = .60

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.level = 0
        self.attempts = self.passes = 0

    @property
    def home_fraction(self):
        return float(self.level == 3)

    def sample(self, rows):
        # 快照按 home、mid、short、close 保存。所有环境练当前难度。
        return torch.full_like(rows, 3 - self.level)

    def update(self, attempts, passes):
        if not self.enabled or self.level == 3:
            return False
        self.attempts += int(attempts)
        self.passes += int(passes)
        if self.attempts < self.WINDOW:
            return False
        promoted = self.passes >= self.PASS_RATE * self.attempts
        self.attempts = self.passes = 0
        self.level += int(promoted)
        return promoted


def lift_counts(contact, clearance, held, airborne):
    """每个控制步 1/30 秒。压桌、碰撞后弹起或中途脱手均不能单独过关。"""
    held = torch.where(contact, held + 1, 0)
    airborne = torch.where(contact & (clearance >= LiftCourse.HEIGHT), airborne + 1, 0)
    return held, airborne, (held >= 15) & (airborne >= 6)


class FineLiftCourse(LiftCourse):
    """V23 在 close 与 short 之间插入五个起点，按无噪声测试结果晋级。"""

    NAMES = ("close", "2mm", "5mm", "10mm", "15mm", "20mm", "short", "mid", "home")
    # 毫米数表示相对 close 的近似增高量。short 沿用原来的实际关节姿态。
    MM = (0, 2, 5, 10, 15, 20, 28)
    SPAN = (.001, .001, .0013, .0016, .002, .0025, .003, .006, .010)
    EXTRA = (0, 8, 12, 20, 28, 36, 48, 96, 300)

    def __init__(self, enabled=True):
        super().__init__(enabled)
        self.level = 1
        self.evaluating = False

    @property
    def home_fraction(self):
        return .70 if self.level == 8 else 0.

    def sample(self, rows):
        # 快照按难度倒序保存。训练时每次复位独立抽样，测试时按奇偶分成两组。
        current = torch.full_like(rows, 8 - self.level)
        if self.evaluating:
            review = rows % 2 == 0
        elif self.enabled:
            review = torch.rand(rows.shape, device=rows.device) < .30
        else:
            return current
        return torch.where(review, 8, current)

    def advance(self, close_rate, current_rate):
        # 复习组的高分不能抵消新起点的失败。两组都达标才增加距离。
        if self.enabled and self.level < 8 and close_rate >= .80 and current_rate >= self.PASS_RATE:
            self.level += 1
            return True
        return False


def approach_progress(previous, current, started, supported):
    """夹持前每缩短 1 mm 得 0.02 分，远离等额扣分。夹持后不再要求手掌回到桌面。"""
    delta = 20. * (previous.clamp_max(.10) - current.clamp_max(.10))
    # 撑桌不能得到正分。距离上限使一次接近的累计收益至多为 2 分。
    return torch.where(started, 0., torch.where(supported, delta.clamp_max(0.), delta))
