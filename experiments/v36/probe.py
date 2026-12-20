"""从标准起点实测抬升后不同持续动作的结果。"""
from pathlib import Path
import traceback
from isaacsim import SimulationApp
app=SimulationApp({"headless":True})
import torch
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.ppo.actor_critic import ActorCritic

@torch.no_grad()
def run():
    n=1536
    torch.manual_seed(53)
    ck=torch.load("logs/ppo_v35_home/continue6_a8yavzdn/after_lift_30.pt",map_location='cpu',weights_only=True)
    net=ActorCritic(97,15).cuda()
    net.load_state_dict(ck['model_state_dict'])
    env=ForwardLiftEnv(n,max_steps=180,device=torch.device('cuda:0'),training=False,randomize=True,render=False,place=True)
    obs=env.reset()
    base=env.action_scale.clone()
    # 两个水平方向等概率正负，竖直方向低方差，检验能否持物横移。
    v=torch.randn(n,3,device='cuda')*base.new_tensor([.8,.8,.18])
    hand=obs.new_zeros((n,9))
    prev=obs.new_zeros((n,15))
    records=[]
    for i in range(510):
        active=env.transport.lifted.clone()
        over=env.transport.over.clone()
        cmd=net.actor(obs).tanh()
        a=torch.cat((v.tanh(),torch.zeros_like(v),hand),1)
        cmd=torch.where(active[:,None],a,cmd)
        env.action_scale=torch.where(active[:,None],base.new_tensor([.006,.006,.004,.009,.009,.009]),base)
        obs,r,t,u,f=env.step(cmd)
        first=env.transport.lifted & ~active
        hand=torch.where(first[:,None],cmd[:,6:],hand)
        s=env._state()
        records.append(torch.cat((s['cube'],s['palm'],f['lifted'][:,None],f['pinch_contact'][:,None],env.transport.eligible[:,None],f['over_bin'][:,None],cmd),1))
        if i%50==0: print('STEP',i,active.sum().item(),over.sum().item(),flush=True)
    torch.save((v.cpu(),torch.stack(records).cpu()),'experiments/v36/probe.pt')
try: run()
except Exception: traceback.print_exc()
finally: app.close()
