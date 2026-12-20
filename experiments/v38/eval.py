"""不同半宽下的配对测试。每个初始位置在所有策略各跑一遍，统计首回合。"""
import argparse,traceback
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument("folder",type=Path)
parser.add_argument("numbers",nargs="+",type=int)
parser.add_argument("--seed",type=int,required=True)
parser.add_argument("--size",type=int,default=256)
parser.add_argument("--steps",type=int,default=732)
args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
import torch
from base import make_env,positions
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Persistent,Memory
from rlpick.ppo.spatial import Spatial,OffsetActor

@torch.no_grad()
def run():
    torch.manual_seed(args.seed)
    ids=[0]+args.numbers
    k=len(ids)
    pos=positions(args.size,args.seed).repeat_interleave(k,0)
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
    bias=obs.new_zeros(len(idx),15)
    for i,j in enumerate(ids[1:],1):
        saved=torch.load(args.folder/f'model_{j:02}.pt',map_location='cpu',weights_only=True)
        layer=Spatial().cuda()
        layer.load_state_dict(saved['spatial'])
        mask=idx%k==i
        bias[mask],draw[mask]=layer.commands(layer.features(env)[mask],draw[mask])
    actor=OffsetActor(net,bias)
    live=torch.ones_like(env.lifted)
    events=live.new_zeros(len(idx),5)
    for step in range(args.steps):
        obs,r,t,u,f=env.step(memory.action(env,actor,obs,draw))
        events|=live[:,None]&torch.stack([f[key] for key in ('grasped','lifted','over_bin','released','success')],1)
        live &= ~(t|u)
        if step in (439,args.steps-1):
            e=events[idx.argsort()].cpu().view(args.size,4,k,5)
            for j,row in zip(ids,e.sum(0).transpose(0,1)):
                print('EVAL',step+1,j,row.tolist(),flush=True)
    torch.save((ids,pos,e),args.folder/f'eval_{args.seed}.pt')
try:run()
except Exception:traceback.print_exc()
finally:app.close()
