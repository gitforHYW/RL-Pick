"""用回合初始位置调节原有策略。参数由真实抓放回报训练，没有指定移动方向。"""
import torch
from torch import nn



class Spatial(nn.Module):
    """四维输入为方块、盒子在桌面局部坐标下的 XY 偏移，输出为回合级持续修正。"""
    def __init__(self):
        super().__init__()
        # 无偏置线性层在标称位置精确保持 V37 动作。最后一个维度是手形协同量。
        self.map=nn.Linear(4,22,bias=False)
        nn.init.zeros_(self.map.weight)
        self.register_buffer("units",torch.tensor([.004]*3+[.002]*3+[.012]*9+
                                                [.125,.16,.04,.07,.085,.036,.14]))

    def features(self,env):
        # 仅读取仿真复位时已有的位置，不追踪目标、计算轨迹或写入姿态。
        from rlpick.sim.scene import CUBE_START, BIN_POSITION
        cube=env.reset_cube_pose[:,:2]-env.origins[:,:2]-self.units.new_tensor(CUBE_START[:2])
        box=env.bin_position[:,:2]-self.units.new_tensor(BIN_POSITION[:2])
        return torch.cat((cube/.020,box/.040),dim=1)

    def commands(self,x,draw,noise=None):
        delta=self.map(x)
        if noise is not None:
            delta=delta+noise
        delta=delta*self.units
        adjusted=draw.clone()
        adjusted[:,0,:3]+=delta[:,15:18]
        adjusted[:,1]+=delta[:,18:]
        return delta[:,:15],adjusted


class OffsetActor:
    """把学习到的每回合修正加在原网络 tanh 之前，保持动作边界。"""
    def __init__(self,model,bias):
        self.model=model
        self.bias=bias

    def actor(self,x):
        return self.model.actor(x)+self.bias
