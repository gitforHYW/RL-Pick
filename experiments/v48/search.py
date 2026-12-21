"""从标准起点试验单 Actor 输入层的条件偏置。真实方块和相对位置观测保持不变。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v47'))
from bank47 import *
out=Path('logs/v48')

def draw(seed,n):
    # 三组分别覆盖中心、外围和姿态盲区。
    rng=torch.Generator().manual_seed(seed)
    x=torch.rand(n,2,generator=rng)*.16-.08
    x[:n//4]*=.375
    a=torch.rand(n,generator=rng)*360-180
    a[:n//4]=15+15*torch.rand(n//4,generator=rng)+90*torch.randint(-2,2,(n//4,),generator=rng)
    return x.cuda(),a.cuda()

def model(n):
    m,e,meter=init(n)
    sd=torch.load('logs/v47/actor_final.pt',map_location='cuda',weights_only=True)
    m.extra=sd['extra']
    m.load_state_dict(sd)
    return m,e,meter

@torch.no_grad()
def probe():
    n=2048
    m,e,g=model(n)
    x,a=draw(48001,n)
    torch.manual_seed(48001)
    print('scale',m.spread[-2:],m.center[-2:],flush=True)
    for i in range(6):
        pose(a)
        e.starts[2][0,:,:2]=run.origin+x
        e.reset_done(torch.ones_like(e.lifted))
        g.reset_all()
        obs=e.initial_obs.clone()
        bias=torch.randn_like(x)*[0,.08,.25,.5,1.,1.5][i]
        alive=torch.ones_like(e.lifted)
        result=torch.zeros(n,5,device='cuda')
        for t in range(392):
            f=run.features(obs,x)
            f[:,-2:]+=bias*m.spread[-2:]
            obs,_,term,timeout,_=e.step(m(f,g.state()))
            result[alive]=torch.stack([e.lifted,e.transport.over,g.placed,g.clear>=6,g.success],1)[alive].float()
            alive&=~(term|timeout|(g.age>=60))
        torch.save((x,a,bias,result),out/f'probe{i}.pt')
        for name,mask in [('yaw',torch.arange(n,device='cuda')<n//4),('outer',x.abs().amax(1)>.05),('neg',x[:,1]<-.05),('pos',x[:,1]>.05)]:
            print('PROBE',i,name,int(mask.sum()),result[mask].sum(0).tolist(),flush=True)
if __name__=='__main__':
    try:probe()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:app.close()
