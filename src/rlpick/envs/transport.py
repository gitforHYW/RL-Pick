"""V34 的无脚本搬运与放置奖励。长度单位为米，接触力为牛顿。"""
import torch


def slide_cost(step_xy, offset_xy, clearance, contact):
    """仅对贴桌的实际滑动扣分。初始位置周围允许微调，停住立即停止扣分。"""
    # 滤除 0.03 mm 的数值扰动，单步最多计 2 mm。手指对捏时减免 80%。
    travel = (step_xy - .00003).clamp(0., .002)
    moving = (offset_xy > .025) & (clearance < .003)
    return 14. * travel * moving * torch.where(contact, .2, 1.)


class Transport:
    """状态按环境隔离。所有一次性奖励只在同一回合第一次完成时支付。"""
    def __init__(self, base, retention=False):
        self.retention = retention
        self.held_steps = torch.zeros_like(base[:,0], dtype=torch.long)
        self.dropped = self.held_steps.bool()
        self.previous = torch.zeros_like(base)
        self.best = torch.zeros_like(base[:,0])
        self.span = torch.ones_like(self.best)
        self.lifted = self.best.bool()
        self.over = self.best.bool()
        self.released = self.best.bool()
        self.eligible = self.best.bool()
        self.in_delivery = self.best.bool()
        self.lost = self.best.long()
        self.settled = self.best.long()

    def reset(self, rows, cube):
        self.held_steps[rows] = 0
        self.dropped[rows] = False
        self.previous[rows] = cube
        self.best[rows] = 0.
        self.span[rows] = 1.
        self.lifted[rows] = self.over[rows] = self.released[rows] = False
        self.eligible[rows] = self.in_delivery[rows] = False
        self.lost[rows] = self.settled[rows] = 0

    def step(self, rewards, passed, contact, cube, base, h, offset, extent, half_xy,
             rim, floor, force, velocity):
        # 到达抬升阈值后保留一次奖金，关闭接近和抓取进度，避免正常松手时扣回抓取分。
        first = passed & ~self.lifted
        for key in ('reach','fingers','grip','lift','posture','success'):
            rewards[key] = rewards[key] * ~self.lifted
        rewards['lift_bonus'] = rewards.pop('success')
        step_xy = (cube[:,:2]-self.previous[:,:2]).norm(dim=1)
        self.previous.copy_(cube)
        rewards['push'] = -slide_cost(step_xy,(cube[:,:2]-base[:,:2]).norm(dim=1),h,contact)
        # 目标在盒口上方，Z 随方块旋转后的实际半高调整。最多给 24 分搬运进度。
        distance = torch.hypot(offset[:,:2].norm(dim=1), offset[:,2]-extent[:,2]-rim-.025)
        self.best = torch.where(first,distance,self.best)
        # 按首次抬起时的实际行程归一化。即使方块距盒口超过 35 cm，第一步靠近也能得分。
        self.span = torch.where(first,(distance-.015).clamp_min(.10),self.span)
        self.lifted |= first
        # 丢失连续对捏后必须重新满足完整抬升判据，防止靠抛掷、推入后补碰得分。
        self.lost = torch.where(contact,0,self.lost+1)
        self.eligible = (self.eligible | passed) & (self.lost <= 2) & (h > .01)
        carrying = self.eligible & contact
        progress = (self.best - distance.clamp_min(.015)).clamp_min(0.) * carrying
        self.best = self.best - progress
        # 同一段路只给一次分，最后 1.5 cm 视为到达。
        rewards['carry'] = 24. * progress / self.span
        inside = (offset[:,:2].abs()+extent[:,:2] < half_xy).all(1)
        bottom = offset[:,2]-extent[:,2]
        above = inside & (bottom >= rim) & (bottom <= rim+.10)
        arrive = carrying & above
        rewards['over_bin'] = 8. * (arrive & ~self.over)
        self.over |= arrive
        # 方块必须由手带进盒口，越界就取消放置资格，不能先经过盒口再从外侧推入。
        self.in_delivery = (self.in_delivery | arrive) & inside & (bottom <= rim+.10)
        if self.retention:
            # 抬升后前两秒每步 0.02，最多 1.2 分。到达盒口后不再鼓励继续捏紧。
            hold = carrying & ~self.over & (self.held_steps < 60)
            self.held_steps += hold.long()
            rewards["hold"] = .02 * hold
            # 连续三帧失去对捏且方块落回桌面附近或明显下落才扣分。
            # 合法投放区域内允许完全松手。每回合最多扣一次，保留抬升净收益。
            lost = self.lifted & ~self.in_delivery & (self.lost >= 3)
            drop = lost & ((h < .01) | (velocity[:,2] < -.25)) & ~self.dropped
            rewards["drop"] = -2. * drop
            self.dropped |= drop
        # 允许缓慢打开手指。四指均无接触才能领奖。
        free = (force <= .05).all(1)
        release = self.in_delivery & free
        rewards['release'] = 4. * (release & ~self.released)
        self.released |= release
        # 稳定放置还要求方块实际位于盒底、低于盒沿，且连续 8 个控制步没有接触。
        slow = (velocity[:,:3].norm(dim=1)<.01) & (velocity[:,3:].norm(dim=1)<.10)
        rest = (self.in_delivery & self.released & self.lifted & free & inside & slow &
                ((bottom-floor).abs()<.008) & (offset[:,2]+extent[:,2]<=rim+.002))
        self.settled = torch.where(rest,self.settled+1,0)
        placed = self.settled >= 8
        rewards['place'] = 40. * (self.settled == 8)
        return placed
