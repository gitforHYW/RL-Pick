"""保留抓取和搬运，联合优化末段松手与撤离。"""
from learn import *

def score(r):
    placed,free,again,move,rise,pad,drift,hits,clear,strict=r.T
    # 固定分母，避免只在容易的样本上松手。末帧再次核对净空和位移。
    clean=(clear>=6)&(again==0)&(move<=.01)&(drift<.06)
    return free*(.5*placed+.6*(1-again)+.3*torch.exp(-hits/2)+.75*torch.exp(-move/.012)
        +.6*(clear>=6)+.5*clean+.25*torch.exp(-drift/.04)+.35*torch.exp(-((rise-.11)/.055)**2))

@torch.no_grad()
def refine():
    torch.manual_seed(47003)
    m,e,meter=init(1024)
    _,x,a,bank=torch.load(out/'bank.pt',weights_only=True,map_location='cuda')
    m.load_state_dict(torch.load(out/'actor_25.pt',weights_only=True))
    center=torch.cat([m.extra,m.extra[:2]*0])
    std=center.new_tensor([.15,.15,.25,.014,.014,.014]+[.32]*9).repeat(7,1)
    std[1:4]*=.6
    std[4]=.15
    std[5:,2]=.14
    for i in range(1,31):
        n=64
        noise=torch.randn(n//2,7,15,device='cuda')
        noise[:,5:,6:]+=torch.randn(n//2,2,1,device='cuda')*1.8
        pop=center+torch.cat((noise,-noise))*std
        ids=torch.randperm(len(x),device='cuda')%n
        r=trial(m,e,meter,bank,x,292 if i<=12 else 285,pop[ids],370)
        value=torch.bincount(ids,weights=score(r),minlength=n)/16
        top=pop[value.topk(10).indices]
        center.lerp_(top.mean(0),.8)
        std[:,:6].lerp_(top.std(0)[:,:6],.25)
        std*=.973
        m.extra=center
        torch.save(m.state_dict(),out/f'actor_b{i}.pt')
        print('ROUND',i,float(value.mean()),flush=True)
        if i%5==0:
            r=trial(m,e,meter,bank,x,270,center,375)
            log(f'VAL {i}',r)
            torch.save(r.cpu(),out/f'b{i}.pt')
if __name__=='__main__':
    try:refine()
    finally:app.close()
