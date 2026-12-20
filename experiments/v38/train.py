"""V38 位置条件 PPO。方块与盒子随机偏移，正负探索样本使用相同局部位置。"""
import argparse
parser=argparse.ArgumentParser()
parser.add_argument("--grasp-only-from",help="加载 V38 检查点，仅优化抓取修正，锁定搬运和放置")
args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
import traceback,torch,tempfile
from pathlib import Path
from base import make_env
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Persistent,Memory
from rlpick.ppo.spatial import Spatial,OffsetActor
from torch.distributions import Normal

def improve(layer,x,eps,sigma,events,progress,grasp_only=False):
    # 三类动作只对实际执行过该动作的回合求概率比。掩码不参与反向传播。
    g,l,o,r,s=events.float().T
    for lo,hi,mask,reward in [(0,15,l>=0,s+.45*l+.1*g),(15,18,l>0,s+.55*o+.25*progress),
                              (18,22,o>0,s+.1*r)]:
        # 跳过整个参数块，避免即使梯度为零仍被显式 copy_ 或优化器修改。
        if grasp_only and lo>=15:
            continue
        inputs=x[mask]
        w=layer.map.weight[lo:hi]
        old=w.detach().clone()
        params=old.clone().requires_grad_()
        std=sigma[lo:hi]
        ref=inputs@old.T
        samples=ref+eps[mask,lo:hi]*std
        returns=reward[mask]
        adv=(returns-returns.mean())/returns.std().clamp_min(.01)
        oldlog=Normal(ref,std).log_prob(samples).sum(1)
        # 以探索尺度归一化可训练增量，避免不同动作的量纲影响更新速度。
        delta=torch.zeros_like(old,requires_grad=True)
        opt=torch.optim.Adam([delta],lr=.045)
        for _ in range(9):
            mean=inputs@(params.detach()+delta*std[:,None]).T
            ratio=(Normal(mean,std).log_prob(samples).sum(1)-oldlog).exp()
            loss=-torch.minimum(ratio*adv,ratio.clamp(.75,1.25)*adv).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                kl=.5*(inputs@delta.T).square().sum(1).mean()
                if kl>.07:break
        with torch.no_grad():
            w.copy_(old+delta*std[:,None])

@torch.no_grad()
def rollout(env,net,layer,pol,idx,eps,sigma):
    env.reset_done(torch.ones_like(env.lifted))
    obs=env.initial_obs.clone()
    x=layer.features(env)
    bias,draw=layer.commands(x,pol.sample(len(idx),False)*pol.scale,eps*sigma)
    actor=OffsetActor(net,bias)
    memory=Memory(env)
    live=torch.ones_like(env.lifted)
    events=live.new_zeros(len(idx),5)
    progress=x.new_zeros(len(idx))
    for step in range(440):
        obs,_,t,u,f=env.step(memory.action(env,actor,obs,draw))
        events|=live[:,None]&torch.stack([f[key] for key in ('grasped','lifted','over_bin','released','success')],1)
        progress+=live*f['rewards']['carry']/24.
        live &= ~(t|u)
    env.action_scale=memory.base
    return x,events,progress

def train():
    torch.manual_seed(171)
    out=Path(tempfile.mkdtemp(dir='logs/ppo_v38',prefix='run_'))
    print('OUTPUT',out,flush=True)
    ck=torch.load(args.grasp_only_from or 'logs/ppo_v37/cand5_30.pt',map_location='cpu',weights_only=True)
    model=ActorCritic(97,15).cuda()
    model.load_state_dict(ck['model_state_dict'])
    pol=Persistent().cuda()
    pol.load_state_dict(ck['persistent'])
    layer=Spatial().cuda()
    model.requires_grad_(False)
    pol.requires_grad_(False)
    if args.grasp_only_from:
        layer.load_state_dict(ck["spatial"])
        frozen=layer.map.weight[15:].detach().clone()
    # 每个盒子保持固定，训练每批重新采样方块，位置范围不改动模型几何。
    n=1024
    boxes=torch.empty(n,2).uniform_(-.05,.05)
    env,idx=make_env(boxes.repeat_interleave(2,0))
    initial=env.starts[2].clone()
    for i in range(1,11):
        span=.02 if i<=3 and not args.grasp_only_from else .03
        offsets=torch.empty(n,2,device='cuda').uniform_(-span,span)
        env.starts[2][0,:,:2]=initial[0,:,:2]+offsets[idx//2]
        eps=torch.randn(n,22,device='cuda')[idx//2]*(1-2*(idx%2))[:,None]
        sigma=eps.new_tensor([.45]*15+[1.]*3+[.8]*4)*(.94**(i-1))
        if args.grasp_only_from:
            # 运输和松手使用原来的位置补偿，不在这些动作上加入探索噪声。
            eps[:,15:]=0
        x,events,progress=rollout(env,model,layer,pol,idx,eps,sigma)
        improve(layer,x,eps,sigma,events,progress,grasp_only=bool(args.grasp_only_from))
        if args.grasp_only_from:
            assert torch.equal(frozen,layer.map.weight[15:])
            assert all(torch.equal(v.cpu(),ck["persistent"][k]) for k,v in pol.state_dict().items())
        print('TRAIN',i,events.sum(0).tolist(),flush=True)
        torch.save(dict(ck,spatial=layer.state_dict(),method='v38_spatial',seed=171,
                        spatial_update=i,cube_span=.03,box_span=.05),out/f'model_{i:02}.pt')
try:train()
except Exception:traceback.print_exc()
finally:app.close()
