"""批量求解 PiPER 的有界阻尼最小二乘逆运动学。只依赖 PyTorch。"""

import torch


def joint_bounds(current, goal, lower, upper, step=.12, lead=.12):
    """返回下一帧关节目标的可行区间。所有张量均为 [环境数, 关节数]，单位 rad。"""
    # goal 是未叠加重力补偿的历史目标。先同时满足机械限位和每步最大改变量。
    low = torch.maximum(lower, goal - step)
    high = torch.minimum(upper, goal + step)
    # 再限制目标与实测角度的偏差。外力可能把关节推到三个约束没有交集的位置。
    # 这种情况下将区间收缩到最靠近实测角度的合法端点，逐步收回跟踪误差。
    return (current - lead).clamp(low, high), (current + lead).clamp(low, high)


def bounded_ik(jacobian, error, damping, current, goal, lower, upper):
    """用活动集法求下一帧目标。输入 J 和末端指令已经使用相同的平移、旋转权重。

    最小化 ||J d - error||² + dᵀ damping d，d 是相对上一个目标的关节增量。
    damping 为正定对角阵。并行环境独立选择受限关节，整个过程留在张量所在设备。
    """
    low, high = joint_bounds(current, goal, lower, upper)
    lo, hi = low - goal, high - goal
    # 正规方程 H d = b。即使姿态接近奇异，阻尼也使自由关节的子矩阵可逆。
    jt = jacobian.transpose(1, 2)
    h = jt @ jacobian + damping
    b = (jt @ error.unsqueeze(-1)).squeeze(-1)
    # 从零增量或最近的可行解起步，始终沿可行方向前进。
    d = torch.zeros_like(goal).clamp(lo, hi)
    locked = lo == hi
    active = locked
    # 6 关节最多逐个加入 6 个约束，另外预留迭代用于释放错误激活的边界。
    # 固定次数避免每轮等待 GPU 回传结果。即使预算耗尽，d 也始终可行。
    for _ in range(10):
        gradient = (h @ d.unsqueeze(-1)).squeeze(-1) - b
        free = ~active
        # 将固定关节的行列清零、对角置 1、右端置 0，令它们在本次求解中不再移动。
        # 其他关节重新分担剩余位移，各环境可以共用一次批量线性求解。
        system = h * (free.unsqueeze(-1) & free.unsqueeze(1)) + torch.diag_embed(active.to(h.dtype))
        direction = torch.linalg.solve_ex(system, (-gradient * free).unsqueeze(-1)).result.squeeze(-1)
        # 哪个关节最先触限，就让整组关节沿同一方向前进到那个点，保留协调关系。
        target = d + direction
        crossing = (target < lo) | (target > hi)
        edge = torch.where(direction > 0, hi, lo)
        fraction = torch.where(crossing, (edge - d) / direction.masked_fill(~crossing, 1.), 1.)
        alpha = fraction.amin(dim=1, keepdim=True).clamp(0., 1.)
        hit = crossing & (fraction <= alpha)
        d = torch.where(hit, edge, d + alpha * direction).clamp(lo, hi)
        # 如果自由方向已经到达最优点，检查固定关节向内移动能否继续降低误差。
        # 在下界且梯度为负、或在上界且梯度为正时，释放违反条件最严重的约束。
        grad_after = (h @ d.unsqueeze(-1)).squeeze(-1) - b
        violation = torch.where(d == lo, -grad_after, grad_after).masked_fill(~active | locked, 0.)
        worst = violation.amax(dim=1, keepdim=True)
        release = (violation == worst) & (worst > 1e-7) & ~crossing.any(dim=1, keepdim=True)
        active = (active | hit) & ~release
    # 末次 clamp 仅消除浮点加减引入的边界舍入误差。
    return (goal + d).clamp(low, high)
