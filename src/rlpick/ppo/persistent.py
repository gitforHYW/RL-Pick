"""持续动作 PPO。沿用原网络的抓取参数，抬升之后以事件为决策时刻。"""
import torch
from torch import nn
from torch.distributions import Normal


class Persistent(nn.Module):
    """同一个策略的低维动作参数。两行分别对应抬升和首次完整进入盒口。"""
    def __init__(self):
        super().__init__()
        # 在标准化空间优化，避免小尺度的竖直速度被水平速度梯度淹没。
        self.mean = nn.Parameter(torch.zeros(2,4))
        self.log_std = nn.Parameter(torch.zeros(2,4))
        self.register_buffer('scale',torch.tensor([[.8,.8,.18,0.],[.42,.42,.22,.85]]))

    def distribution(self):
        return Normal(self.mean,self.log_std.exp())

    def sample(self,n,explore):
        # 预先抽取两次独立噪声，实际没有抵达该状态的样本不用于更新。
        return self.distribution().sample((n,)) if explore else self.mean.expand(n,-1,-1)


class Memory:
    """每个环境独立保留最后一次抓取指令。复位后第一步由原 Actor 重新覆盖。"""
    def __init__(self,env):
        self.base = env.action_scale.clone()
        self.mobile = self.base.new_tensor([.006,.006,.004,.009,.009,.009])
        self.hand = self.base.new_zeros((env.num_envs,9))

    @torch.no_grad()
    def action(self,env,net,obs,draw):
        # 沿用观测中的两个历史标记。没有手工填入运动方向、目标坐标或松手指令。
        lifted = obs[:,-2:-1] > .5
        over = obs[:,-1:] > .5
        original = net.actor(obs).tanh()
        self.hand = torch.where(lifted,self.hand,original[:,6:])
        command = torch.where(over,draw[:,1],draw[:,0])
        # 维持腕部朝向。末端速度持续到下一事件，手指协同量可正可负。
        xyz = command[:,:3].tanh()
        hand = (self.hand + command[:,3:]).clamp(-1,1)
        env.action_scale = torch.where(lifted,self.mobile,self.base)
        return torch.where(lifted,torch.cat((xyz,torch.zeros_like(xyz),hand),1),original)


def improve(policy,samples,valid,returns):
    """每个事件在每回合至多一次。用该状态的批平均回报作基线，按完整长动作计算概率比。"""
    result=[]
    for j in range(2):
        active=valid[:,j]
        # 夹持阶段保持原指令，只有三个速度维参与概率计算。
        width=3+j
        x=samples[active,j,:width]
        scores=returns[active,j]
        if len(x)<12 or scores.std()<1e-6:
            continue
        advantage=(scores-scores.mean())/scores.std()
        mu=policy.mean[j,:width].detach().clone().requires_grad_()
        ls=policy.log_std[j,:width].detach().clone().requires_grad_()
        old=Normal(mu.detach().clone(),ls.detach().clone().exp())
        old_log=old.log_prob(x).sum(1)
        opt=torch.optim.Adam([mu,ls],lr=.07)
        for epoch in range(12):
            dist=Normal(mu,ls.exp())
            ratio=(dist.log_prob(x).sum(1)-old_log).exp()
            loss=-torch.minimum(ratio*advantage,ratio.clamp(.75,1.25)*advantage).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                ls.clamp_(-2.8,.25)
                kl=torch.distributions.kl_divergence(old,Normal(mu,ls.exp())).sum()
                if kl>.25:
                    break
        with torch.no_grad():
            policy.mean[j,:width].copy_(mu)
            policy.log_std[j,:width].copy_(ls)
        result.append((j,len(x),round(kl.item(),3)))
    return result
