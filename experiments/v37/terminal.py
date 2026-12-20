"""V37 整回合 PPO 对照。抓取后继续执行 V36 的无噪声搬运，最终回报只回传抓取动作。"""
import traceback
from pathlib import Path
from isaacsim import SimulationApp
app=SimulationApp({"headless":True})
import torch
from torch.distributions import Normal
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Persistent,Memory

out=Path("logs/ppo_v37")
# 名称、解冻范围、学习率、是否增加中间反馈、探索标准差倍率
cases=[('last','last',2e-6,False,1.),('full','full',5e-7,False,1.),
       ('mixed','last',2e-6,True,1.),('bias','bias',5e-5,False,1.),
       ('fingers','fingers',1e-5,False,1.),('quiet','last',2e-6,False,.25)]
k=len(cases)
m=256
def train():
    torch.manual_seed(378)
    ck=torch.load('logs/ppo_v36/run_s5ns0njz/model_12.pt',map_location='cpu',weights_only=True)
    policy=Persistent().cuda()
    policy.load_state_dict(ck['persistent'])
    policy.requires_grad_(False)
    nets=[];opts=[]
    for name,scope,lr,_,_ in cases:
        net=ActorCritic(97,15).cuda()
        net.load_state_dict(ck['model_state_dict'])
        net.requires_grad_(False)
        if scope=='full':
            net.actor.requires_grad_(True)
        elif scope=='bias':
            net.actor[-1].bias.requires_grad_(True)
        else:
            net.actor[-1].requires_grad_(True)
            if scope=='fingers':
                for p in net.actor[-1].parameters():
                    # 只允许输出的后九行接受梯度，保留机械臂映射。
                    p.register_hook(lambda g: torch.cat([torch.zeros_like(g[:6]),g[6:]]))
        nets.append(net)
        opts.append(torch.optim.Adam(net.actor.parameters(),lr=lr))
    env=ForwardLiftEnv(m*k,max_steps=180,device=torch.device('cuda:0'),render=False,training=False,randomize=True,place=True)
    env.reset()
    base=env.action_scale.clone()
    draw=policy.sample(m*k,False)*policy.scale
    std=base.new_tensor([.018]*6+[.04]*9)[None,:]*base.new_tensor([c[-1] for c in cases])[:,None]
    for batch in range(1,6):
        env.reset_done(torch.ones_like(env.lifted))
        obs=env.initial_obs.clone()
        live=torch.ones_like(env.lifted)
        events=live.new_zeros(m*k,5)
        memory=Memory(env)
        history=[]
        with torch.no_grad():
            for step in range(440):
                # 每个策略独立收集自己的 on-policy 轨迹。各组共享标准正态随机数。
                means=torch.stack([net.actor(obs[i::k]) for i,net in enumerate(nets)],1)
                eps=torch.randn(m,1,15,device='cuda')
                raw=means+eps*std
                class Sample:
                    def actor(self,x):
                        return raw.flatten(0,1)
                action=memory.action(env,Sample(),obs,draw)
                # 抬升后的动作不来自本轮更新的高斯分布，不能纳入 PPO 的概率比。
                history.append((obs,raw,means,live & ~env.transport.lifted))
                obs,r,t,u,f=env.step(action)
                events|=live[:,None]&torch.stack([f[key] for key in ('grasped','lifted','over_bin','released','success')],1)
                live &= ~(t|u)
        env.action_scale=base.clone()
        states,raw,means,valid=[torch.stack(v) for v in zip(*history)]
        del history
        for i,(name,scope,lr,mixed,_) in enumerate(cases):
            # 每回合的终点奖励传回全部抓取动作，gamma=1。批均值基线避免旧 Critic 引入偏差。
            e=events[i::k].float()
            ret=e[:,4]+(.35*e[:,1]+.05*e[:,0] if mixed else 0.)
            advantage=(ret-ret.mean())/ret.std().clamp_min(.01)
            mask=valid[:,i::k]
            adv=advantage.expand_as(mask)[mask]
            x=states[:,i::k][mask]
            a=raw[:,:,i][mask]
            ref=means[:,:,i][mask]
            noise=std[i]
            old=Normal(ref,noise).log_prob(a).sum(1)
            opt=opts[i]
            net=nets[i]
            for epoch in range(4):
                for idx in torch.randperm(len(x),device='cuda').split(8192):
                    logp=Normal(net.actor(x[idx]),noise).log_prob(a[idx]).sum(1)
                    ratio=(logp-old[idx]).exp()
                    loss=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.actor.parameters(),.5)
                    opt.step()
                with torch.no_grad():
                    kl=.5*((net.actor(x)-ref)/noise).square().sum(1).mean().item()
                if kl>.003:break
            print('PPO',batch,name,e.sum(0).tolist(),kl,flush=True)
            torch.save(dict(ck,model_state_dict=net.state_dict(),method='terminal_'+name,
                            seed=378,update=batch),out/f'{name}_{batch}.pt')
try:train()
except Exception:traceback.print_exc()
finally:app.close()
