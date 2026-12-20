"""保持 V36 搬运策略不变，按整回合的真实放置结果搜索抓取 Actor 输出偏置。"""
import sys,traceback
from pathlib import Path
folder=Path("logs/ppo_v37")
from isaacsim import SimulationApp
app=SimulationApp({"headless":True})
import torch
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Persistent,Memory

@torch.no_grad()
def run():
    torch.manual_seed(729)
    ck=torch.load("logs/ppo_v36/run_s5ns0njz/model_12.pt",map_location='cpu',weights_only=True)
    net=ActorCritic(97,15).cuda()
    net.load_state_dict(ck['model_state_dict'])
    policy=Persistent().cuda()
    policy.load_state_dict(ck['persistent'])
    # 96 组，每组 24 个位置。每批用新样本重复筛选，保留原模型作为对照。
    k,m=96,24
    n=k*m
    env=ForwardLiftEnv(n,max_steps=180,device=torch.device("cuda:0"),training=False,randomize=True,render=False,place=True)
    env.reset()
    draw=policy.sample(n,False)*policy.scale
    base=env.action_scale.clone()
    offsets=base.new_zeros(k,15)
    original=net.actor[-1].bias.clone()
    elite=offsets[:8].clone()
    for batch in range(6):
        # 前八个复测上轮候选。按 3 种强度扰动最终层，未编辑控制器或目标。
        offsets=elite.repeat(12,1)
        noise=torch.randn_like(offsets)
        noise*=base.new_tensor([.0008,.003,.009]).repeat_interleave(32)[:,None]
        noise[:,6:]*=4.
        noise[:8]=0
        offsets+=noise*(.85**batch)
        offsets[0]=0
        # 交错排列环境。各候选初始位置由相同分布独立随机采样。
        ids=torch.arange(n,device='cuda')%k
        env.reset_done(torch.ones_like(env.lifted))
        obs=env.initial_obs.clone()
        live=torch.ones_like(env.lifted)
        events=live.new_zeros(n,5)
        memory=Memory(env)
        # 原网络在 tanh 之前输出。将一个候选偏置固定使用整个回合。
        class Trial:
            def actor(self,x):
                return net.actor(x)+offsets[ids]
        trial=Trial()
        for step in range(440):
            a=memory.action(env,trial,obs,draw)
            obs,_,t,u,f=env.step(a)
            events|=live[:,None]&torch.stack([f[key] for key in ('grasped','lifted','over_bin','released','success')],1)
            live &= ~(t|u)
        env.action_scale=base.clone()
        score=events.view(m,k,5).sum(0)
        # 只使用最终放稳次数选择，训练筛选集的最高分不能当独立成功率。
        best=score[:,4].topk(8).indices
        elite=offsets[best].clone()
        print('SEARCH',batch,'base',score[0].tolist(),'best',score[best[:3]].tolist(),flush=True)
        torch.save((offsets.cpu(),score.cpu()),folder/f'population_{batch}.pt')
        state={key:val.clone() for key,val in ck['model_state_dict'].items()}
        state['actor.4.bias']=(original+elite[0]).cpu()
        torch.save(dict(ck,model_state_dict=state,method='v37_search',seed=729),folder/f'search_{batch}.pt')
try:run()
except Exception:traceback.print_exc()
finally:app.close()
