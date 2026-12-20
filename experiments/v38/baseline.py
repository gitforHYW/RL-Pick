from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
import traceback, torch
from base import make_env,positions
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Persistent,Memory
@torch.no_grad()
def run():
    pos=positions(384,10249)
    env,idx=make_env(pos[:,2:])
    env.starts[2][0,:,:2]+=pos.cuda()[idx,:2]
    env.reset_done(torch.ones_like(env.lifted))
    obs=env.initial_obs.clone()
    ck=torch.load('logs/ppo_v37/cand5_30.pt',map_location='cpu',weights_only=True)
    net=ActorCritic(97,15).cuda()
    net.load_state_dict(ck['model_state_dict'])
    pol=Persistent().cuda()
    pol.load_state_dict(ck['persistent'])
    memory=Memory(env)
    draw=pol.sample(len(idx),False)*pol.scale
    live=torch.ones_like(env.lifted)
    events=live.new_zeros(len(idx),5)
    for step in range(480):
        obs,r,t,u,f=env.step(memory.action(env,net,obs,draw))
        events|=live[:,None]&torch.stack([f[key] for key in ('grasped','lifted','over_bin','released','success')],1)
        live &= ~(t|u)
    e=events[idx.argsort()].cpu()
    print('BASE',e.view(-1,4,5).sum(0),flush=True)
    torch.save((pos,e),'logs/ppo_v38/base.pt')
try:run()
except Exception:traceback.print_exc()
finally:app.close()
