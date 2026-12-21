"""学生部署只需要 PyTorch。输入为物理状态、上一动作和本回合初始 XY 偏移。"""
import torch
from torch import nn


def features(obs, xy):
    # 删除原观测 74:80 的重复相对位置、接触计时和撑桌信息，以及末尾两个事件标记。
    # 80:95 保留四个指腹相对位置和盒口目标相对位置。xy 单位为米。
    return torch.cat((obs[:, :74], obs[:, 80:95], xy / .03), dim=1)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        # buffer 参与存档和设备迁移，不参与梯度更新。
        self.register_buffer('center', torch.zeros(91))
        self.register_buffer('spread', torch.ones(91))
        self.register_buffer('scale', torch.ones(6))
        self.actor = nn.Sequential(
            nn.Linear(91, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 15), nn.Tanh(),
        )

    def forward(self, x):
        return self.actor(((x - self.center) / self.spread).clamp(-6, 6))
