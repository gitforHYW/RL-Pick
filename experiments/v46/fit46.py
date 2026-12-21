"""用短回合探索最后一层的低秩更新，所有参数在部署前合并，保持单 Actor。"""
from ordered import *

def basis(h,ok):
    # 以隐藏状态的统计结构选方向，无动作示教。增加对旧策略手指张开时激活突变的覆盖。
    h=h[:,ok].float()
    t=torch.arange(len(h),device=h.device)[:,None]
    windows=torch.exp(-.5*((t-t.new_tensor([257,272,281,289,301]))/7)**2)
    weight=torch.where(t<222,20.,1.)
    a=h.flatten(0,1)
    return torch.linalg.solve(a.T@(h*weight[:,:,None]).flatten(0,1)+torch.eye(h.shape[2],device=h.device)*.3,h.sum(1).T@(windows*weight))

@torch.no_grad()
def trial(m,meter,x,bank,t,weights,proj,horizon):
    e=run.env
    obs=restore(e,bank[t])
    meter.clear()
    for _ in range(horizon):
        f=run.features(obs,x)
        h=m.actor[:-2](((f-m.center)/m.spread).clamp(-6,6))
        a=m.actor[-2](h)+((h@proj)[:,:,None]*weights).sum(1)
        obs,_,_,_,_=e.step(a.tanh())
    return metrics(torch.stack(meter.path))

def save(m,w,p,it):
    sd=m.state_dict()
    sd['actor.6.weight']=sd['actor.6.weight']+(p@w).T
    torch.save(sd,out/f'flat_{it}.pt')
    torch.save((w,p),out/f'params_{it}.pt')

def main():
    torch.manual_seed(46008)
    m,raw=setup(1024)
    m.requires_grad_(False)
    meter=PathMeter(raw)
    x,a,bank,h,ok=torch.load('logs/v45/bank.pt',weights_only=True,map_location='cuda')
    proj=basis(h,ok)
    center=torch.zeros(len(proj.T),15,device='cuda')
    # 从现有策略搬运和松手时的动作方差中抽出手指协同探索方向。
    mu=m.actor[-2](h[245:305:2,ok].float()).flatten(0,1)[:,6:]
    axis=torch.linalg.eigh(torch.cov(mu.T))[1][:,-1]
    axis=axis/axis.abs().max()
    for it in range(1,33):
        t=255 if it<=18 else 230 if it<=26 else 195 if it<=30 else 0
        k=128
        scale=torch.tensor([.10,.37,.19]+[.025]*3+[.11]*9,device='cuda')
        eps=torch.randn(k//2,len(center),15,device='cuda')*scale
        eps[:,:,6:]+=torch.randn(k//2,len(center),1,device='cuda')*axis*1.03
        w=center+torch.cat([eps,-eps])*.85**((it-1)//5)
        w[0]=center
        ids=torch.randperm(len(x),device='cuda')%k
        r=trial(m,meter,x,bank,t,w[ids],proj,370-t)
        values=torch.zeros(k,device='cuda').scatter_add_(0,ids,r[:,0])/8
        top=values.topk(8).indices
        center=.10*center+.90*(w[top]*torch.softmax(values[top]*6,0)[:,None,None]).sum(0)
        print('TRAIN',it,t,round(float(values.max()),3),r[:,1:5].sum(0).int().tolist(),flush=True)
        save(m,center,proj,it)
        if it in (1,5,10,14,18,22,26,30,32):
            log(f'VAL {it}',trial(m,meter,x,bank,t,center.expand(len(x),-1,-1),proj,370-t))
if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
