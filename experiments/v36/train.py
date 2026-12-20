"""从方案六第30轮继续训练。真实 home 抓取，不重置到半空，不改成功判据。"""
import traceback, tempfile
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--resume",type=Path,help="从包含持续动作参数的 V36 检查点继续")
parser.add_argument("--updates",type=int,default=12,help="额外采集多少个训练批次")
parser.add_argument("--seed",type=int,default=129)
args=parser.parse_args()
if args.updates<=0:
    parser.error("训练批次必须为正")
from isaacsim import SimulationApp
app=SimulationApp({"headless":True})
import torch
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Persistent, Memory, improve

@torch.no_grad()
def collect(env,net,policy,explore,horizon):
    n=env.num_envs
    env.reset_done(torch.ones_like(env.lifted))
    obs=env.initial_obs.clone()
    samples=policy.sample(n,explore)
    draw=samples*policy.scale
    memory=Memory(env)
    live=torch.ones_like(env.lifted)
    events=live.new_zeros(n,4)
    scores=obs.new_zeros((n,2))
    best=obs.new_zeros(n)
    for step in range(horizon):
        cmd=memory.action(env,net,obs,draw)
        obs,r,t,u,f=env.step(cmd)
        terms=f['rewards']
        events |= live[:,None] & torch.stack((f['lifted'],f['over_bin'],f['released'],f['success']),1)
        # 用真实物体到达盒口、脱手、放稳奖励给两次决策分配回报。
        outcome=terms['release']+terms['place']
        scores[:,0]+=live*(terms['carry']+terms['over_bin']+outcome+terms['hold']+terms['drop'])
        scores[:,1]+=live*(outcome+terms['drop'])
        # 盒口边缘松手容易碰壁。只有夹住进入后，才奖励进一步深入盒口。
        offset=(env._state()['cube']-env.bin_position)[:,:2].norm(dim=1)
        inside=(1.-offset/.14).clamp(0.,1.)
        best=torch.maximum(best,inside*live*env.transport.in_delivery*f['pinch_contact'])
        live &= ~(t|u)
    scores[:,1]+=6*best
    env.action_scale=memory.base
    return samples,events,scores

def train():
    torch.manual_seed(args.seed)
    root=Path("logs/ppo_v36")
    root.mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(dir=root,prefix="run_"))
    print("OUTPUT",out,flush=True)
    source=str(args.resume or 'logs/ppo_v35_home/continue6_a8yavzdn/after_lift_30.pt')
    ck=torch.load(source,map_location='cpu',weights_only=True)
    net=ActorCritic(97,15).cuda()
    net.load_state_dict(ck['model_state_dict'])
    net.requires_grad_(False)
    policy=Persistent().cuda()
    start=0
    if args.resume:
        # 每批从旧策略开始建立新的近端更新，跨批次只需保存高斯参数。
        policy.load_state_dict(ck["persistent"])
        start=ck["update"]
    else:
        # 首次采样来自本次零均值高斯探索，按实际物体进展做一次 PPO 更新，不拟合轨迹。
        v,r=torch.load('experiments/v36/probe.pt',map_location='cuda',weights_only=True)
        ok=r[:,:,6].bool()
        dist=(r[:,:,:3]-r.new_tensor([.31,.17,.127])).norm(dim=2)
        valid=ok.any(0)
        initial=dist[ok.float().argmax(0),torch.arange(len(v))]
        best=dist.masked_fill(~r[:,:,8].bool(),10).amin(0)
        scores=24*(initial-best).relu()/initial.clamp_min(.1)+8*r[:,:,9].amax(0)
        x=v.new_zeros(len(v),2,4)
        x[:,0,:3]=v/policy.scale[0,:3]
        improve(policy,x,torch.stack((valid,valid&False),1),scores[:,None].expand(-1,2))
        del v,r
    env=ForwardLiftEnv(1024,max_steps=180,device=torch.device('cuda:0'),training=False,randomize=True,render=False,place=True)
    env.reset()
    for i in range(start+1,start+args.updates+1):
        x,events,ret=collect(env,net,policy,True,420)
        metrics=improve(policy,x,events,ret)
        print("TRAIN",i,events.sum(0).tolist(),metrics,"MEAN",(policy.mean*policy.scale).detach().tolist(),flush=True)
        saved={k:v for k,v in ck.items() if k!='optimizer_state_dict'}
        saved.update(source=source,method="persistent",persistent=policy.state_dict(),update=i,seed=args.seed,num_envs=1024)
        torch.save(saved,out/f'model_{i:02}.pt')
        if i%6==0 or i==start+args.updates:
            _,ev,_=collect(env,net,policy,False,732)
            print("EVAL",i,ev.sum(0).tolist(),flush=True)
try: train()
except Exception: traceback.print_exc()
finally: app.close()
