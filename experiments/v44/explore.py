"""短程对照。以 PPO 的裁剪目标在最后一层权重空间探索，部署时仍是原网络。
不指定手往哪运动。仅用现有策略的隐藏特征找出对接近松手时刻影响较大的权重方向。
"""
from measure import *
from reward import terminal_score,gentle

def directions(m,data,z,ev):
    # 岭回归求两个隐藏空间方向。拟合的是神经元响应时间窗口，不拟合任何示教动作。
    ok=ev[:,4]
    t=torch.arange(0,len(data),3,device='cuda')[:,None]
    dt=t-z[ok,5]
    h=m.actor[:-2](data[::3,ok,:91]).flatten(0,1)
    target=torch.stack([(-.5*((dt+b)/14)**2).exp() for b in [42,9]],2).reshape(-1,2)
    return torch.linalg.solve(h.T@h+torch.eye(h.shape[1],device='cuda')*.8,h.T@target)

def shift(samples,score):
    # 相同起点分别施加正负扰动。以两者回报之差抵消初始位置难度。
    adv=score-score.roll(len(score)//2)
    adv=adv/adv.std().clamp_min(.001)
    delta=torch.zeros_like(samples[0],requires_grad=True)
    opt=torch.optim.Adam([delta],lr=.05)
    for _ in range(12):
        ratio=((samples-.5*delta)*delta).sum((1,2)).exp()
        loss=-torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if .5*delta.square().sum().item()>.20: break
    return delta.detach()

def main():
    n=512
    torch.manual_seed(44811)
    m,meter=setup(n)
    m.load_state_dict(torch.load(out/'flat_20.pt',map_location='cpu',weights_only=True))
    m.requires_grad_(False)
    _,x,a=positions(44810,[n,0,0,0])
    zero=torch.zeros(380,n,15,device='cuda')
    pose(a)
    d,e=run.rollout([m],x,zero,380)
    z=meter.read(d)
    basis=directions(m,d,z,e)
    _,x,a=positions(44100,[n,0,0,0])
    scale=torch.tensor([.18]*3+[.045]*3+[.22]*9,device='cuda')
    layer=m.actor[-2]
    for it in range(1,7):
        _,p,b=positions(44811+it,[n//2,0,0,0])
        pose(b.repeat(2))
        eps=torch.randn(n//2,2,15,device='cuda')
        eps=torch.cat((eps,-eps))
        # 同一回合的权重扰动固定。前向钩子仅用于并行模拟每个副本的不同权重。
        def perturb(module,args,output):
            return output+((args[0]@basis)[:,:,None]*eps).sum(1)*scale
        handle=layer.register_forward_hook(perturb)
        meter.reset()
        try: data,v=run.rollout([m],p.repeat(2,1),zero,380)
        finally: handle.remove()
        z=meter.read(data)
        score=v[:,4]*terminal_score(z)
        change=shift(eps,score)
        layer.weight.add_((basis@(change*scale)).T)
        print('EXPLORE',it,int(v[:,4].sum()),float(score.mean()),flush=True)
        if it%3==0:
            # 完全移除扰动，用独立单 Actor 评估。
            pose(a)
            meter.reset()
            data,v=run.rollout([m],x,zero,380)
            z=meter.read(data)
            valid=v[:,4]
            print('VALID',20+it,int(valid.sum()),int((gentle(z)&valid).sum()),float((terminal_score(z)*valid).mean()),z[valid,:5].median(0).values.tolist(),flush=True)
            torch.save((v.cpu(),z.cpu()),out/f'val_{20+it}.pt')
            torch.save(m.state_dict(),out/f'flat_{20+it}.pt')

if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
