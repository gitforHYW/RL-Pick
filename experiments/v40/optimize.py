"""一个双输出 Critic 分别拟合最终放置、分段事件两种折扣回报。"""
import torch
from torch import nn
from copy import deepcopy

names = ['final_gae','event_gae','final_mc','event_mc']
gamma = .999


def targets(data):
    # 原始列分别保存 91 维归一化输入、15 维均值、5 个首次事件和有效标志。
    g,l,_,_,s = data[:,:,106:111].unbind(-1)
    rewards = torch.stack((s,s+.1*g+.3*l),-1)
    ret = rewards.clone()
    for t in reversed(range(len(ret)-1)):
        ret[t] += gamma*ret[t+1]
    return rewards,ret


def fit(critic,opt,x,y,steps):
    for _ in range(steps):
        ids = torch.randint(len(x),(2048,),device=x.device)
        loss = (critic(x[ids])-y[ids]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def experiment(rollout,base,sigma,root,n):
    critic = nn.Sequential(nn.Linear(91,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),
                           nn.Linear(256,128),nn.ELU(),nn.Linear(128,2)).cuda()
    opt = torch.optim.Adam(critic.parameters(),lr=.0003,fused=True)
    data = torch.load(root/'warm.pt',map_location='cuda',weights_only=True)
    _,returns = targets(data)
    # 先按整条轨迹切分，避免邻帧同时出现在训练和验证中。
    mask = data[:,:,-1].bool()
    test = mask & ((torch.arange(n,device='cuda')%5)==0)
    train = mask & ~test
    x = data[:,:,:91]
    fit(critic,opt,x[train],returns[train],2400)
    with torch.no_grad():
        truth = returns[test]
        error = critic(x[test])-truth
        print('CRITIC',len(truth),'rmse',error.square().mean(0).sqrt().tolist(),
              'explained variance',(1-error.var(0)/truth.var(0)).tolist(),flush=True)
    torch.save(critic.state_dict(),root/'critic_warm.pt')
    models = [deepcopy(base) for _ in names]
    opts = [torch.optim.Adam(m.parameters(),lr=1e-5,fused=True) for m in models]
    for it in range(1,7):
        # 各组相同位置和探索噪声。训练按 400 步有限任务，评估保留完整 732 步。
        xy = (torch.rand(n//4,2,device='cuda')*.06-.03).repeat(4,1)
        noise = (torch.randn(400,n//4,15,device='cuda')*sigma).repeat(1,4,1)
        d,ev = rollout(models,xy,noise,400)
        print('ROUND',it,ev.view(4,-1,5).sum(1).tolist(),flush=True)
        update(d,noise,critic,models,opts,sigma)
        _,y = targets(d)
        valid = d[:,:,-1].bool()
        fit(critic,opt,d[:,:,:91][valid],y[valid],300)
        for name,model in zip(names,models):
            torch.save(model.state_dict(),root/f'{name}_{it}.pt')
        torch.save(critic.state_dict(),root/f'critic_{it}.pt')
    validate(rollout,base,root,n)


def update(d,noise,critic,models,opts,sigma):
    with torch.no_grad():
        rewards,ret = targets(d)
        valid = d[:,:,-1].bool()
        v = critic(d[:,:,:91])*valid[:,:,None]
        adv = rewards-v
        adv[:-1] += gamma*v[1:]
        for t in reversed(range(len(d)-1)):
            adv[t] += gamma*.99*adv[t+1]
    for j,(m,opt) in enumerate(zip(models,opts)):
        group = slice(j*d.size(1)//4,(j+1)*d.size(1)//4)
        keep = valid[:,group]
        batch = d[:,group][keep]
        x,old = batch[:,:91],batch[:,91:106]
        eps = noise[:len(d),group][keep]/sigma
        # MC 用完整折扣回报减 Critic 基线，相当于 lambda=1。
        a = (adv if j<2 else ret-v)[:,group,j%2][keep]
        a = (a-a.mean())/a.std().clamp_min(.001)
        policy = m.actor[:-1]
        # 全批更新，固定标准差。tanh 变换在新旧概率比中抵消。
        for epoch in range(6):
            before = deepcopy(m.state_dict())
            shift = (policy(x)-old)/sigma
            ratio = ((eps*shift-.5*shift.square()).sum(1)).exp()
            loss = -torch.minimum(a*ratio,a*ratio.clamp(.9,1.1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            with torch.no_grad():
                kl = .5*((policy(x)-old)/sigma).square().sum(1).mean().item()
            if not kl <= .005:
                m.load_state_dict(before)
                opt.state.clear()
                if epoch == 0:
                    for group_opt in opt.param_groups: group_opt['lr'] *= .5
                    continue
                break
        print(names[j],epoch+1,'KL attempted',kl,'lr',opt.param_groups[0]['lr'],flush=True)


def validate(rollout,base,root,n):
    # 同一批 128 个筛选位置，比较 4 种策略在第 3、6 轮的表现。
    labels = [f'{name}_{it}' for it in (3,6) for name in names]
    models = [deepcopy(base) for _ in labels]
    for name,m in zip(labels,models):
        m.load_state_dict(torch.load(root/f'{name}.pt',weights_only=True))
    xy = torch.rand(n//8,2,generator=torch.Generator().manual_seed(40331))*.06-.03
    _,ev = rollout(models,xy.cuda().repeat(8,1),torch.zeros(732,n,15,device='cuda'))
    scores = ev.view(8,-1,5).sum(1).tolist()
    for k,v in zip(labels,scores): print('VALID',k,v,flush=True)
    best = max(range(8),key=lambda j:(scores[j][4],scores[j][0]))
    (root/'selected.txt').write_text(labels[best])
