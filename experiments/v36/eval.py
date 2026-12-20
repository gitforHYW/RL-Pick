"""对多个检查点在相同的局部方块位置和盒子位置上进行确定性回放。"""
from pathlib import Path
import sys, traceback
folder=Path(sys.argv.pop(1))
paths=sorted(folder.glob('model_*.pt'))
from isaacsim import SimulationApp
app=SimulationApp({"headless":True})
import torch
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Persistent,Memory

@torch.no_grad()
def check():
    torch.manual_seed(49261)
    size=128
    k=len(paths)
    commands=[]
    for path in paths:
        ck=torch.load(path,weights_only=True,map_location='cpu')
        policy=Persistent()
        policy.load_state_dict(ck['persistent'])
        commands.append(policy.mean*policy.scale)
    net=ActorCritic(97,15).cuda()
    net.load_state_dict(ck['model_state_dict'])
    # 盒子固定在原桌面位置，方块随机，另用 play_ppo 同时随机两者。
    env=ForwardLiftEnv(size*k,max_steps=180,render=False,device=torch.device('cuda:0'),training=False,place=True)
    env.reset()
    env.starts[2][0,:,:2]+=torch.empty(size,2,device='cuda').uniform_(-.006,.006).repeat_interleave(k,dim=0)
    env.reset_done(torch.ones_like(env.lifted))
    draw=torch.stack(commands).cuda().repeat(size,1,1)
    memory=Memory(env)
    obs=env.initial_obs.clone()
    live=torch.ones_like(env.lifted)
    events=live.new_zeros(len(obs),5)
    finished=live.long().fill_(-1)
    for step in range(762):
        action=memory.action(env,net,obs,draw)
        obs,r,t,u,f=env.step(action)
        events[:,:4]|=live[:,None]&torch.stack((f['lifted'],f['over_bin'],f['released'],f['success']),1)
        finished[live & f['success']]=step
        live &= ~(t|u)
        # 额外继续仿真 30 帧，检查方块是否仍在盒内静止，防止只短暂满足判定。
        events[:,4]|=(finished>=0)&(step==finished+30)&f['success']
    for p,row in zip(paths,events.view(size,k,5).sum(0)):
        print('TEST',p.stem,row.tolist(),flush=True)
    torch.save(events.cpu(),folder/'test_events.pt')
try: check()
except Exception: traceback.print_exc()
finally: app.close()
