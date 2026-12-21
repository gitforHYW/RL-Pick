"""第一层预激活探索，部署仍然只保存一个 91→15 的 Student。"""
import run
from run import torch, features, keys


@torch.no_grad()
def collect(models, xy, white, perturb, steps=400):
    env = run.env
    env.starts[2][0,:,:2] = run.origin+xy
    live = torch.ones_like(env.lifted)
    env.reset_done(live)
    obs = env.initial_obs.clone()
    events = live.new_zeros(len(xy),len(keys))
    rows = []
    # 每个模型对应同样大小的一批环境。第一层扰动仅在训练期间启用。
    first = [m.actor[0] for m in models]
    rest = [m.actor[1:-1] for m in models]
    for t in range(steps):
        z = ((features(obs,xy)-models[0].center)/models[0].spread).clamp(-6,6)
        mu = torch.cat([f(layer(a)+e) for layer,f,a,e in zip(first,rest,z.chunk(len(models)),perturb.chunk(len(models)))])
        obs,_,term,timeout,info = env.step((mu+white[t]).tanh())
        hit = torch.stack([info[k] for k in keys],1) & live[:,None]
        rows.append(torch.cat([z,mu,hit&~events,live[:,None]],1))
        events |= hit
        live &= ~(term|timeout)
    return torch.stack(rows),events


if __name__=='__main__':
    from probe import setup, folder, sample, app
    try:
        torch.manual_seed(41401)
        k = 512
        model = setup(k*6)
        xy = sample(144,torch.Generator().manual_seed(41199),n=k,core_m=.05,outer_m=.08)
        basis = torch.load(folder/'basis.pt',weights_only=True).cuda()
        torch.manual_seed(41431)
        delta = torch.randn(k,24,device='cuda') @ basis.T
        scales = [0,.001,.0025,.005,.01,.02]
        eps = torch.cat([delta*s for s in scales])
        noise = torch.zeros(400,6*k,15,device='cuda')
        order = torch.randperm(k*6,device='cuda')
        _,res = collect([model],xy.repeat(6,1)[order],noise,eps[order])
        ev = res[order.argsort()].reshape(6,k,5).cpu()
        torch.save((xy.cpu(),ev),folder/'latent.pt')
        for name,mask in [('core',xy.abs().amax(1)<=.05),('ring',xy.abs().amax(1)>.05)]:
            v = ev[:,mask.cpu(),4]
            for tag,s in zip(scales,v):
                print(name,tag,int(s.sum()),int((~v[0]&s).sum()),int((v[0]&~s).sum()),flush=True)
    finally:
        app.close()
