"""单网络。在同一输出层加入释放标志、相对腕位与原输出的交互特征，初始均为零。"""
import torch
from policy46 import SpatialActor

class Actor47(SpatialActor):
    def __init__(self):
        super().__init__()
        self.register_buffer('extra',torch.zeros(5,15))
    def policy(self,x,state,weights):
        f=torch.exp(-.5*(((.30*x[:,None,87:89]-self.grid)/self.width)**2).sum(-1))
        latent=(f[:,:,None]*self.spatial).sum(1)
        z=((x-self.center)/self.spread).clamp(-6,6)
        z[:,87:89]+=latent[:,:2]
        logits=self.actor[:-1](z)+latent[:,2:]
        # 扩展的四维观测在松手前为零，不改变已有抓取。所有动作方向由回报优化。
        u=(state[:,:,None]*weights[...,:4,:]).sum(1)
        if weights.shape[-2]>5:
            # 接近盒底时也允许微调松手过程，避免刚分离就再次擦碰。
            d=.30*x[:,86:89]
            f=torch.exp(-.5*((d[:,2:3]-x.new_tensor([.065,.045]))/.011)**2-.5*(d[:,:2]/.09).square().sum(1,keepdim=True))
            u=u+(1-state[:,:1])*(f[:,:,None]*weights[...,5:7,:]).sum(1)
        action=(logits+u+state[:,:1]*logits*weights[...,4,:]).tanh()
        if weights.shape[-2]==8:
            # 旋转和平移是增量指令，可用可学习的 sigmoid 输出门平滑减速。
            # 手指是绝对位置控制，保留原输出，避免减速时重新合手。
            gate=torch.sigmoid(weights[...,7,0:1]+weights[...,7,1:2]*state[:,3:4])
            action[:,:6]*=1-state[:,:1]*gate
        return action
    def forward(self,x,state):
        return self.policy(x,state,self.extra)
