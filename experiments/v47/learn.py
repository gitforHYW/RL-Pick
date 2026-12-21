"""反向课程与交叉熵法训练撤离。每个样本使用固定的一组网络参数。"""
from bank47 import *

def reward(r):
    # 上升、指腹净空、稳定进盒与保持无接触同时计分。位移在第一次完全松手时开始累计。
    placed,free,again,move,rise,pad,drift,hits,clear,strict=r.T
    up=(rise/.09).clamp(0,1)
    smooth=torch.exp(-((rise-.106)/.046)**2)
    open_space=((pad+.04)/.075).clamp(0,1)
    still=torch.exp(-move/.016)
    straight=torch.exp(-drift/.045)
    return free*(.38*placed+.52*up+.22*smooth+.26*open_space+.35*straight+
        .42*(1-again)+.21*torch.exp(-hits/2)+.35*still+.40*(clear>=6)+.45*strict)

def log(tag,r):
    a=r[r[:,1]>0]
    print(tag,'score',round(float(reward(r).mean()),3),'place/release/hit/clear/strict',
        a[:,[0,1,2]].sum(0).int().tolist(),int((a[:,8]>=6).sum()),int(a[:,9].sum()),
        'med_mm',[round(float(z)*1000,1) for z in a[:,3:7].median(0).values],flush=True)

@torch.no_grad()
def trial(m,e,meter,bank,x,t,weights,stop=354):
    s,stats=bank[t]
    obs=restore(e,s)
    for k,v in stats.items():getattr(meter,k).copy_(v)
    for i in range(t,stop):
        action=m.policy(run.features(obs,x),meter.state(),weights)
        obs,*_=e.step(action)
    return meter.record()

@torch.no_grad()
def train():
    torch.manual_seed(47002)
    m,e,meter=init(1024)
    width,x,a,bank=torch.load(out/'bank.pt',weights_only=True,map_location='cuda')
    center=m.extra.clone()
    # 各特征的初始搜索尺度，正负方向等概率。横向位移、上升量和手指均可学习。
    std=torch.tensor([.85,.85,1.2,.065,.065,.065]+[1.35]*9,device='cuda')[None].repeat(5,1)
    std[1:4]*=.45
    std[4]=.70
    log('BASE',trial(m,e,meter,bank,x,285,center))
    for i in range(1,26):
        t=298 if i<=6 else 292 if i<=12 else 285 if i<=20 else 270
        n=64
        noise=torch.randn(n//2,5,15,device='cuda')
        pop=center+torch.cat((noise,-noise))*std
        pop[0]=center
        ids=torch.randperm(len(x),device='cuda')%n
        results=trial(m,e,meter,bank,x,t,pop[ids])
        # 剔除尚未有效释放的副本，早期采样只评价撤离动作。
        num=torch.bincount(ids,weights=results[:,1],minlength=n)
        value=torch.bincount(ids,weights=reward(results),minlength=n)/num.clamp_min(1)
        top=pop[value.topk(9).indices]
        center.lerp_(top.mean(0),.85)
        std.lerp_(top.std(0),.38)
        std*=.975
        m.extra.copy_(center)
        torch.save(m.state_dict(),out/f'actor_{i}.pt')
        print('TRAIN',i,t,round(float(value.mean()),3),round(float(value.max()),3),flush=True)
        if i in (3,6,9,12,16,20,25):
            r=trial(m,e,meter,bank,x,285,center)
            log(f'VAL {i}',r)
            torch.save(r.cpu(),out/f'val_{i}.pt')
if __name__=='__main__':
    try:train()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:app.close()
