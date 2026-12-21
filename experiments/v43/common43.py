"""V43 使用原有单策略和控制器，复位时同时随机化方块位置和真实偏航。"""
import sys
from pathlib import Path
exp=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(exp/name) for name in ('v42','v41','v40','v39')]
from yaw import run,pose,start,torch,app
from encoding import inputs
out=Path('logs/v43')
out.mkdir(parents=True,exist_ok=True)
source=Path('logs/v42/flat_140.pt')

def init(n):
    m=start(n)
    m.load_state_dict(torch.load(source,map_location='cpu',weights_only=True))
    run.features=lambda o,x:inputs(o,x,'flat')
    return m

def positions(seed,counts):
    rng=torch.Generator().manual_seed(seed)
    width=torch.repeat_interleave(torch.tensor([30,50,60,80]),torch.tensor(counts))
    xy=(torch.rand(len(width),2,generator=rng)*2-1)*width[:,None]/1000
    angle=torch.rand(len(width),generator=rng)*360-180
    order=torch.randperm(len(width),generator=rng)
    return [z[order].cuda() for z in (width,xy,angle)]

def stats(width,xy,ev):
    for mm in (30,50,60,80):
        v=ev[width==mm]
        print(mm,len(v),v.sum(0).tolist(),flush=True)
    for i in range(-80,80,10):
        v=ev[(width==80)&(xy[:,1]*1000>=i)&(xy[:,1]*1000<i+10)]
        print('Y',i,len(v),v.sum(0).tolist(),flush=True)

if __name__=='__main__':
    try:
        n=3072
        m=init(n)
        w,x,a=positions(43011,[384,512,640,1536])
        pose(a)
        _,v=run.rollout([m],x,torch.zeros(400,n,15,device='cuda'),400)
        torch.save(tuple(q.cpu() for q in (w,x,a,v)),out/'baseline.pt')
        stats(w,x,v)
    finally: app.close()
