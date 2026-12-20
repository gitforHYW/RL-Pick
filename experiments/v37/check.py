"""同批次比较候选模型。每一组共享局部方块和盒子位置，单副本只统计一个回合。"""
from pathlib import Path
import argparse,traceback
p=argparse.ArgumentParser()
p.add_argument('models',nargs='+')
p.add_argument('--n',type=int,default=128)
p.add_argument('--seed',type=int,default=41822)
p.add_argument('--steps',type=int,default=732)
args=p.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({"headless":True})
import torch
from pxr import Gf
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.sim.scene import BIN_POSITION
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Persistent,Memory

out=Path('logs/ppo_v37')
models=['original']+args.models
k=len(models)
n=args.n
# 场景创建前生成随机位置。世界原点不同，但相邻 k 份场景的几何关系一致。
g=torch.Generator().manual_seed(args.seed)
boxes=torch.empty(n,2).uniform_(-.02,.02,generator=g)
cubes=torch.empty(n,2).uniform_(-.006,.006,generator=g)
class Paired(ForwardLiftEnv):
    def _configure_boxes(self,stage,paths):
        self.boxes={}
        self.indices={}
        for i,path in enumerate(paths):
            dx,dy=boxes[i//k].tolist()
            pos=(BIN_POSITION[0]+dx,BIN_POSITION[1]+dy,BIN_POSITION[2])
            stage.GetPrimAtPath(path+'/BoxPlacement').GetAttribute('xformOp:translate').Set(Gf.Vec3d(*pos))
            self.boxes[path]=pos
            self.indices[path]=i

@torch.no_grad()
def run():
    torch.manual_seed(args.seed)
    nets=[]
    policy=Persistent().cuda()
    for name in models:
        path=out/(name+'.pt') if name!='original' else Path('logs/ppo_v36/run_s5ns0njz/model_12.pt')
        ck=torch.load(path,map_location='cpu',weights_only=True)
        net=ActorCritic(97,15).cuda()
        net.load_state_dict(ck['model_state_dict'])
        nets.append(net)
        if name=='original':
            policy.load_state_dict(ck['persistent'])
        else:
            assert all(torch.equal(ck['persistent'][key],v.cpu()) for key,v in policy.state_dict().items())
    env=Paired(n*k,max_steps=180,training=False,render=False,place=True,device=torch.device('cuda:0'))
    env.reset()
    idx=torch.tensor([env.indices[s.split('/PiPERAllegro')[0]] for s in env.robot.prim_paths],device='cuda')
    order=idx.argsort()
    env.starts[2][0,:,:2]+=cubes.cuda()[idx//k]
    env.reset_done(torch.ones_like(env.lifted))
    obs=env.initial_obs.clone()
    live=torch.ones_like(env.lifted)
    events=live.new_zeros(n*k,5)
    memory=Memory(env)
    draw=policy.sample(n*k,False)*policy.scale
    class Trial:
        def actor(self,x):
            ordered=x[order]
            return torch.stack([net.actor(ordered[i::k]) for i,net in enumerate(nets)],1).flatten(0,1)[idx]
    trial=Trial()
    for step in range(args.steps):
        a=memory.action(env,trial,obs,draw)
        obs,_,t,u,f=env.step(a)
        events|=live[:,None]&torch.stack([f[key] for key in ('grasped','lifted','over_bin','released','success')],1)
        live &= ~(t|u)
        if step in (299,439,args.steps-1):
            results=events[order].reshape(n,k,5)
            for name,row in zip(models,results.sum(0)):
                print('EVAL',step+1,name,row.tolist(),flush=True)
    torch.save((models,boxes,cubes,results.cpu()),out/f'eval_{args.seed}.pt')
try:run()
except Exception:traceback.print_exc()
finally:app.close()
