"""反向课程第一步，在抓取后的短回合里探索单 Actor 最后一层。只按真实回报选择参数。"""
from reverse import *
import os

def basis(h,ok):
    # 对隐藏特征做岭回归，找出主要影响搬运末段、较少改变抓取的权重方向。
    # 窗口只用于选择参数空间，不提供动作、目标轨迹或在线相位信号。
    h=h[:,ok].float()
    t=torch.arange(len(h),device=h.device)[:,None]
    windows=torch.exp(-.5*((t-torch.tensor([254,270,285,299],device=h.device))/8)**2)
    weight=torch.where(t<218,12.,1.)
    a=h.flatten(0,1)
    return torch.linalg.solve(a.T@(h*weight[:,:,None]).flatten(0,1)+torch.eye(h.shape[2],device=h.device)*.2,
                              h.sum(1).T@(windows*weight))

def score(v,z):
    # 延续 V44 的最终质量分。只有稳定入盒才计分，轻放达标额外奖励一次。
    return v*(terminal_score(z)+.25*gentle(z))

@torch.no_grad()
def rollout(m,meter,x,s,t,weights,proj):
    e=run.env
    obs=restore(e,s)
    meter.reset()
    n=len(x)
    alive=torch.ones(n,device='cuda',dtype=torch.bool)
    success=torch.zeros_like(alive)
    active=[]
    # 每个副本使用不同的静态权重，整个回合不变。部署时直接把权重合并回 Linear。
    for step in range(t,358):
        active.append(alive)
        f=run.features(obs,x)
        h=m.actor[:-2](((f-m.center)/m.spread).clamp(-6,6))
        a=m.actor[-2](h)+((h@proj)[:,:,None]*weights).sum(1)
        obs,_,term,timeout,info=e.step(a.tanh())
        success|=alive&info['success']
        alive=alive&~(term|timeout)
    z=meter.read(torch.stack(active).unsqueeze(-1))
    return success,z

def log(tag,v,z):
    ok=v&z[:,6].bool()
    print(tag,'won',int(ok.sum()),'gentle',int((ok&gentle(z)).sum()),'score',round(float(score(v,z).mean()),4),
          'median',z[ok,:5].median(0).values.cpu().numpy().round(4).tolist() if ok.any() else '-',flush=True)

def save(m,w,p,it):
    sd=m.state_dict()
    sd['actor.6.weight']=sd['actor.6.weight']+(p@w).T
    torch.save(sd,out/f'flat_{it}.pt')

def main():
    torch.manual_seed(45801)
    m,meter=setup(1024)
    m.requires_grad_(False)
    x,a,bank,h,ok=torch.load(out/'bank.pt',weights_only=True,map_location='cuda')
    proj=basis(h,ok)
    # 每个候选策略在 8 个环境测试。随机重排候选与环境的对应，避免固定位置偏好。
    center=torch.zeros(4,15,device='cuda')
    scale=torch.tensor([.16,.16,.24]+[.05]*3+[.18]*9,device='cuda')
    for it in range(1,25):
        t=255 if it<=9 else 230 if it<=17 else 195 if it<=21 else 0
        anneal=.86**((it-1)//3)
        count=128
        eps=torch.randn(count//2,4,15,device='cuda')
        delta=torch.cat((eps,-eps))*scale*anneal
        weights=center+delta
        weights[0]=center
        ids=torch.randperm(len(x),device='cuda')%count
        v,z=rollout(m,meter,x,bank[t],t,weights[ids],proj)
        value=score(v,z)
        returns=torch.zeros(count,device='cuda').scatter_add_(0,ids,value)/8
        # 交叉熵法只预搜索参数，避免早期 PPO 只采到完全相同的高抛动作。
        top=returns.topk(10).indices
        center=.15*center+.85*weights[top].mean(0)
        print('ROUND',it,t,round(float(returns.mean()),3),round(float(returns.max()),3),int((gentle(z)&v).sum()),flush=True)
        save(m,center,proj,it)
        if it in (3,6,9,13,17,21,24):
            v,z=rollout(m,meter,x,bank[t],t,center.expand(len(x),-1,-1),proj)
            log(f'VAL {it}',v,z)
            torch.save((v.cpu(),z.cpu(),center.cpu(),proj.cpu()),out/f'check_{it}.pt')

if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
