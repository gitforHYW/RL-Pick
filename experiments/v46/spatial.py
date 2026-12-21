"""用反向课程搜索新增的空间特征权重。初始群体无指定运动方向。"""
from ordered import *
from policy46 import SpatialActor

def make(n):
    old,raw=setup(n)
    m=SpatialActor().cuda().eval()
    m.load_state_dict(old.state_dict(),strict=False)
    m.requires_grad_(False)
    return m,PathMeter(raw)

@torch.no_grad()
def simulate(m,meter,x,bank,t,w,duration):
    e=run.env
    obs=restore(e,bank[t])
    meter.clear()
    for _ in range(duration):
        f=run.features(obs,x)
        obs,_,_,_,_=e.step(m.compute(f,w))
    path=torch.stack(meter.path)
    return metrics(path),path

def main():
    torch.manual_seed(46052)
    m,meter=make(1024)
    x,a,bank,h,ok=torch.load('logs/v45/bank.pt',weights_only=True,map_location='cuda')
    mu=m.actor[-2](h[245:305:2,ok].float()).flatten(0,1)[:,6:]
    axis=torch.linalg.eigh(torch.cov(mu.T))[1][:,-1]
    axis=axis/axis.abs().max()
    center=m.spatial.clone()
    for it in range(1,42):
        t=255 if it<=22 else 230 if it<=31 else 195 if it<=37 else 0
        k=128 if it<=20 else 64
        # 先扩大角度和位置上的探索，成功后收窄。协同扰动方向来自原策略手指动作协方差。
        scale=torch.tensor([.37,.34,.10,.50,.27]+[.013]*3+[.06]*9,device='cuda')
        eps=torch.randn(k//2,len(center),17,device='cuda')*scale
        eps[:,:,8:]+=torch.randn(k//2,len(center),1,device='cuda')*axis*.54
        w=center+torch.cat([eps,-eps])*.82**((it-1)//5)
        w[0]=center
        ids=torch.randperm(len(x),device='cuda')%k
        r,path=simulate(m,meter,x,bank,t,w[ids],365-t)
        values=torch.zeros(k,device='cuda').scatter_add_(0,ids,r[:,0])*(k/len(x))
        top=values.topk(7).indices
        center=.12*center+.88*(w[top]*torch.softmax(values[top]*6,0)[:,None,None]).sum(0)
        print('TRAIN',it,t,round(float(values.max()),3),r[:,1:5].sum(0).int().tolist(),flush=True)
        m.spatial.copy_(center)
        torch.save(m.state_dict(),out/f'actor_{it}.pt')
        if it in (1,5,10,15,19,22,26,31,37,41):
            v,path=simulate(m,meter,x,bank,t,center,365-t)
            log(f'VAL {it}',v)
            torch.save((v.cpu(),path.cpu()),out/f'trace_{it}.pt')

if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
