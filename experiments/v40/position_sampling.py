"""位置课程的分区采样，可脱离仿真单独测试。"""
import torch


def sample(inner, generator=None, *, n=256, core_m=.03, outer_m=.05):
    # 在大正方形中拒绝落在中心小正方形内的点，确保新增外圈按面积均匀采样。
    def rand(count):
        return torch.rand(count, 2, generator=generator)*2-1
    core = rand(inner)*core_m
    ring = torch.empty(0,2)
    while len(ring) < n-inner:
        candidate = rand(n)*outer_m
        ring = torch.cat([ring, candidate[candidate.abs().amax(1)>core_m]])
    xy = torch.cat([core,ring[:n-inner]])
    return xy[torch.randperm(n,generator=generator)].cuda()


