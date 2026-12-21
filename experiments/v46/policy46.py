"""单 Actor，保留 V43 的 91 维观测、动作与全部权重。用径向基函数扩充特征。
所有附加权重初始为零。前向过程无阶段判断、时间输入、期望动作或动作切换。
"""
import torch
from student import Student

class SpatialActor(Student):
    def __init__(self):
        super().__init__()
        # 状态空间网格。第 87、88 列为盒口目标相对方块的有符号 Y 和 Z 差，乘 .30 后单位为米。
        # 核的尺度覆盖盒口周边与下降区。初始权重为零时，输出与 V43 完全相同。
        self.register_buffer('grid',torch.tensor([[.13,-.02],[.075,-.02],[.02,-.02],
                                                [.02,.025],[.02,.065],[-.025,.005]]))
        self.register_buffer('width',torch.tensor([.045,.035]))
        self.register_buffer('spatial',torch.zeros(6,17))
    def compute(self,x,w):
        features=torch.exp(-.5*(((.30*x[:,None,87:89]-self.grid)/self.width)**2).sum(-1))
        # 前两列形成第一层投影的低秩更新，其余列扩展最后一个线性层。
        # 批量训练可同时计算多套权重；部署只存储选中的一套。
        latent=(features[:,:,None]*w).sum(1)
        z=((x-self.center)/self.spread).clamp(-6,6)
        z[:,87:89]+=latent[:,:2]
        return (self.actor[:-1](z)+latent[:,2:]).tanh()
    def forward(self,x):
        return self.compute(x,self.spatial)
