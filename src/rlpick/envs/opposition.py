"""V32 方向软约束。只读手指姿态，不改关节指令。"""
import torch
from torch.nn.functional import normalize

# 末节局部 xy z 系中朝向受夹物体的代表方向，来自标定组的反接触力。
# 圆弧表面没有唯一法向量。中指、无名指沿用与食指相同的局部轴假设。
LOCAL = ((.11,.78,.56),(.14,.57,.78),(.11,.78,.56),(.11,.78,.56))


def pad_directions(q, local):
    """将局部方向转到世界坐标。PhysX 四元数顺序为 xyzw。"""
    local = local.expand_as(q[..., :3])
    v = torch.linalg.cross(q[..., :3], local) * 2
    return local + q[...,3:] * v + torch.linalg.cross(q[..., :3],v)


def opposition(rel, directions, power=1):
    """返回最佳手指对的综合评分和用于消融实验的分项。"""
    # 由拇指指向每根普通指。两端必须同时指向对方，背向不会得到高分。
    other = (0,2,3)
    line = normalize(rel[:,other]-rel[:,1:2],dim=-1)
    thumb = (directions[:,1:2]*line).sum(-1)
    finger = -(directions[:,other]*line).sum(-1)
    face = ((1.+torch.minimum(thumb,finger))*.5).clamp(0.,1.)
    # 同时检查方块在两指之间，以及更远那根指头的距离，避免远处空捏。
    u = normalize(rel,dim=-1)
    sides = ((1.-(u[:,1:2]*u[:,other]).sum(-1))*.5).clamp(0.,1.)
    d = rel.norm(dim=-1)
    near = torch.exp(-torch.maximum(d[:,1:2],d[:,other])/.06)
    position = near*sides.pow(power)
    return (position*face).amax(1),position.amax(1),face.amax(1)


def directed_potential(gap, rel, directions, power=1):
    """沿用 V31 的 10 cm 开始、3 cm 全开的门控。夹住后仍按实际几何评分，避免进度归零。"""
    gate = ((.10-gap)/.07).clamp(0.,1.)
    value = opposition(rel,directions,power)[0]
    return gate * value
