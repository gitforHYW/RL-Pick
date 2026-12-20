"""从同一个第 42 轮检查点出发，六组各做十轮独立 PPO 更新。"""
from pathlib import Path
import tempfile, json, traceback
from isaacsim import SimulationApp
app=SimulationApp({"headless":True})
import torch
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.rollout_buffer import Transition, RolloutBuffer
from rlpick.ppo.update import PPOConfig, update_ppo

# 每项依次为学习率、标准差倍率、均值正则系数。所有组的 KL 上限相同。
cases=dict(control=(5e-6,1.,.01),quiet=(5e-6,.25,.01),slow=(2e-7,1.,.01),
           both=(2e-7,.25,.01),no_penalty=(5e-6,1.,0.),after_lift=(1e-4,1.,0.))
n,k=512,len(cases)
out=Path(tempfile.mkdtemp(prefix="sweep_",dir="logs/ppo_v35_home"))
print("OUTPUT",out,flush=True)
ck=torch.load("logs/ppo_v34_home/run_fp6c6naj/model_0042.pt",weights_only=True,map_location="cpu")
torch.manual_seed(17)
device=torch.device('cuda:0')
nets=[]; opts=[]; buffers=[]
for name,(lr,noise,penalty) in cases.items():
    net=ActorCritic(97,15).to(device)
    net.load_state_dict(ck['model_state_dict'])
    with torch.no_grad():
        net.log_std.add_(torch.tensor(noise).log().item())
    if name=='after_lift':
        # 第倒数第二列是曾经抬起标志。只训练该列，抬起前 Actor 输出与原模型完全相同。
        # Critic 仍更新全部参数。这里没有引入第二个策略或任何预设搬运动作。
        mask=torch.zeros_like(net.actor[0].weight)
        mask[:,-2]=1.
        for param in net.actor.parameters():
            param.requires_grad_(False)
        net.actor[0].weight.requires_grad_(True).register_hook(lambda grad:grad*mask)
        net.log_std.requires_grad_(False)
    nets.append(net)
    opts.append(torch.optim.Adam(net.parameters(),lr=lr))
    buffers.append(RolloutBuffer())

@torch.no_grad()
def evaluate(env,tag):
    # 训练前后同一个物理副本使用同一个位置。相邻六个副本有相同的局部坐标。
    env.course.enabled=False
    env.reset_done(torch.ones_like(env.lifted))
    obs=env.initial_obs.clone()
    live=torch.ones_like(env.lifted)
    frames=[]
    for step in range(732):
        action=torch.stack([net.actor(obs[i::k]).tanh() for i,net in enumerate(nets)],1).flatten(0,1)
        obs,r,t,u,f=env.step(action)
        terms=f['rewards']
        frames.append(torch.stack([f['grasped'],f['lifted'],f['over_bin'],f['released'],f['success'],
                                   terms['carry'],terms['hold'],terms['drop'],r],1)*live[:,None])
        live &= ~(t|u)
    data=torch.stack(frames).view(-1,n,k,9).cpu()
    torch.save(data,out/(tag+'.pt'))
    for name,m in zip(cases,data.unbind(2)):
        print(tag,name,m.amax(0)[:,:5].sum(0).tolist(),m.sum(0)[:,5:].mean(0).tolist(),flush=True)

def run():
    env=ForwardLiftEnv(n*k,max_steps=180,device=device,training=True,render=False,place=True)
    env.action_scale[:3]=env.tensor(ck['exploration']['xyz_scale'])
    env.reset()
    initial=env.starts[2].clone()
    torch.manual_seed(91727)
    xy=torch.empty(n,2,device=device).uniform_(-.006,.006).repeat_interleave(k,dim=0)
    env.starts[2][0,:,:2]+=xy
    evaluate(env,'before')
    # 每组分 32 批从 home 开始，整个过程均由当前策略采样。环境本身不再二次随机化。
    torch.manual_seed(17)
    group=torch.arange(n,device=device).repeat_interleave(k)%32
    def reset(rows):
        # 共享随机位置，以免不同方法遇到不同的难度。
        coords=torch.empty(n,2,device=device).uniform_(-.006,.006).repeat_interleave(k,dim=0)
        env.starts[2][0,:,:2]=initial[0,:,:2]+coords
        env.reset_done(rows)
    reset(torch.ones_like(env.lifted))
    obs=env.initial_obs.clone()
    schedule={round(i*732/32):i for i in range(1,32)}
    for step in range(709+320):
        if step%100==0: print("STEP",step,flush=True)
        with torch.no_grad():
            # 复用标准高斯扰动，每个网络仍按自己的均值、标准差与动作概率采样。
            from rlpick.ppo.actor_critic import _squashed_log_prob
            eps=torch.randn(n,15,device=device)
            samples=[]
            for i,net in enumerate(nets):
                dist,val=net._distribution(obs[i::k],None)
                raw=dist.loc+eps*dist.scale
                samples.append((raw,_squashed_log_prob(dist,raw),val))
            action=torch.stack([s[0].tanh() for s in samples],1).flatten(0,1)
            nxt,r,t,u,f=env.step(action)
            done=t|u
            if step>=709:
                for i,(raw,lp,val) in enumerate(samples):
                    nv=nets[i].critic(nxt[i::k]).squeeze(-1)
                    buffers[i].add(Transition(obs[i::k],raw,lp,val,r[i::k],nv,done[i::k],u[i::k]))
            if step+1 in schedule:
                done |= group==schedule[step+1]
            if done.any():
                reset(done)
            obs=torch.where(done[:,None],env.initial_obs,nxt)
        count=step+1-709
        if count<=0 or count%32: continue
        update=count//32
        for i,(name,(lr,noise,penalty)) in enumerate(cases.items()):
            batch=buffers[i].make_batch(.997,.95,device)
            buffers[i].clear()
            cfg=PPOConfig(minibatch_size=2048,target_kl=.003,mean_penalty_coef=penalty)
            # 各组按相同顺序打乱，不让提前停止改变下一轮的探索噪声。
            with torch.random.fork_rng(devices=[0]):
                torch.cuda.manual_seed(1700+update)
                metrics=update_ppo(nets[i],opts[i],batch,cfg)
            with (out/'metrics.jsonl').open('a') as log:
                print(json.dumps(dict(method=name,update=update,**metrics)),file=log)
            if update%2==0:
                state=dict(ck,model_state_dict=nets[i].state_dict(),optimizer_state_dict=opts[i].state_dict(),
                           update=update,total_steps=n*32*update,learning_rate=lr,reward_version=35,
                           training_version=35,target_kl=.003,mean_penalty_coef=penalty,seed=17,
                           evaluation=None,method=name,noise_multiplier=noise,course=env.course_state())
                torch.save(state,out/f'{name}_{update:02}.pt')
        print("UPDATE",update,flush=True)
    env.starts[2].copy_(initial)
    env.starts[2][0,:,:2]+=xy
    evaluate(env,'after')
try:
    run()
except Exception:
    traceback.print_exc()
finally:
    app.close()
