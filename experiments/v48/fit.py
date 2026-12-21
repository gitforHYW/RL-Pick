"""以放置为主回报，分上下文更新小网络。旧模型全部冻结。"""
from search import *
from context48 import *

def samples(n,seed):
    torch.manual_seed(seed)
    x=torch.rand(n,2,device='cuda')*.16-.08
    a=torch.rand(n,device='cuda')*360-180
    k=n//4
    x[:k]*=.375
    a[:k]=15+torch.rand(k,device='cuda')*15+90*torch.randint(-2,2,(k,),device='cuda')
    # 更多样本来自正负 Y 边缘；保留一部分完整均匀分布。
    x[k:3*k,1]=(.05+torch.rand(2*k,device='cuda')*.03)*torch.sign(x[k:3*k,1])
    return x,a

@torch.no_grad()
def episode(m,e,g,x,a,bias):
    pose(a)
    e.starts[2][0,:,:2]=run.origin+x
    e.reset_done(torch.ones_like(e.lifted))
    g.reset_all()
    obs=e.initial_obs.clone()
    live=torch.ones_like(e.lifted)
    result=x.new_zeros((len(a),5))
    for t in range(408):
        u=act(m,run.features(obs,x),g.state(),bias,e.transport.lifted)
        obs,_,term,timeout,_=e.step(u)
        clean=(g.clear>=6)&~g.again&(g.motion<=.01)&(g.drift<.06)
        status=torch.stack([e.lifted,e.transport.over,g.placed,g.clear>=6,clean],1)
        result=torch.where(live[:,None],status.float(),result)
        live&=~(term|timeout|(g.age>=60))
    return result

def reward(r):
    return r@r.new_tensor([.12,.08,.68,.07,.05])

def update(sd,p,noise,r):
    # 每个基函数基于附近样本估计基线，策略更新方向来自高于基线的探索。
    w=kernel(sd['centers'],p)
    w/=w.sum(1,keepdim=True).clamp_min(.1)
    y=reward(r)
    adv=w*y-(w@y)[:,None]*w
    grad=adv@noise
    scale=((adv.abs().sum(1,keepdim=True)).clamp_min(.19))
    return grad/scale

@torch.no_grad()
def main():
    n=1536
    m,e,g=model(n)
    grid=torch.cartesian_prod(torch.linspace(-.08,.08,9,device='cuda'),
        torch.linspace(-.08,.08,17,device='cuda'),torch.arange(-45.,45.,5,device='cuda'))
    sd={'centers':grid,'coef':grid.new_zeros(len(grid),5)}
    limits=grid.new_tensor([1.,1.,.16,.16,.18])
    # 从先导试验预估输入层梯度，零扰动试验单独用作配对基线。
    for i in (1,2,3):
        x,a,b,r=torch.load(out/f'probe{i}.pt',map_location='cuda',weights_only=True)
        sd['coef'][:,:2]+=.35*update(sd,coordinates(x,a),b,r)
    vx,va=samples(n,48100)
    best=-1
    for i in range(17):
        if i%4==0:
            b=predict(coordinates(vx,va),sd)
            v=episode(m,e,g,vx,va,b)
            val=float(reward(v).mean())
            print('VALID',i,val,[q.sum(0).int().tolist() for q in v.chunk(4)],flush=True)
            torch.save((vx,va,v),out/f'valid{i}.pt')
            torch.save(dict(actor=m.state_dict(),context=sd),out/f'actor_{i}.pt')
            if val>best:
                best=val
                torch.save(dict(actor=m.state_dict(),context=sd),out/'actor_best.pt')
        if i==16:break
        x,a=samples(n,48200+i)
        p=coordinates(x,a)
        scale=x.new_tensor([.22,.22,.034,.034,.035])*(1-.55*i/16)
        noise=torch.randn(n,5,device='cuda')*scale
        b=predict(p,sd)+noise*strength(p)
        r=episode(m,e,g,x,a,b)
        grad=update(sd,p,noise,r)
        sd['coef']=(sd['coef']+.92*grad).clamp(-limits,limits)
        print('TRAIN',i+1,r.sum(0).int().tolist(),flush=True)
        torch.save((x,a,b,r),out/f'ep{i+1}.pt')
if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:app.close()
