"""探索试验后的 PPO 续训。训练期根据网格内成功率调整初始位置采样概率。
策略始终只读原 91 维观测，两个独立对照组均为单个 Actor。
"""
import os
import time
from probe import setup, folder, torch, app
from train import restore
from run import rollout, sigma
from optimize import fit, targets, deepcopy
from position_sampling import sample


class Frontier:
    """16×16 网格统计近期放置成败。保留均匀采样，重点探索既有成功又有失败的格子。"""
    def __init__(self):
        self.hist = torch.zeros(2,256,device='cuda')
        xy,events = torch.load(folder/'probe.pt',weights_only=True)
        self.observe(xy.cuda(),events[0,:,4].cuda().float())

    def observe(self,xy,score):
        bins = ((xy+.08)*100).long().clamp(0,15)
        ids = bins[:,0]*16+bins[:,1]
        self.hist *= .95
        self.hist.scatter_add_(1,ids.expand(2,-1),torch.stack((score,1-score)))

    def draw(self,k):
        # 2D 局部平滑帮助尚未充分探索的邻格。方块初始坐标与任务实际坐标一致。
        cnt = torch.nn.functional.avg_pool2d(self.hist.view(2,16,16),3,1,1)*9
        sm = self.hist + .2*cnt.flatten(1)
        p = (sm[0]+.25)/(sm.sum(0)+.5)
        weight = .15+(4*p*(1-p)).square()
        ids = torch.multinomial(weight,k,replacement=True)
        return (torch.stack((ids//16,ids%16),1)+torch.rand(k,2,device='cuda')-8)*.01


def update(actor,critic,optimizer,vo,d,noise,limit,clip):
    # 完整回合 MC 优势。Actor 的回报只包含首次稳定放置 1 分。
    mask = d[:,:,-1].bool()
    _,returns = targets(d)
    y = returns[mask]
    rows = d[mask]
    x,old = rows[:,:91],rows[:,91:106]
    eps = noise[:len(d)][mask]/sigma
    with torch.no_grad():
        adv = y[:,0] - critic(x)[:,0]
        adv = (adv-adv.mean())/adv.std().clamp_min(.001)
    policy = actor.actor[:-1]
    accepted,kl = 0,0.
    for _ in range(8):
        saved = deepcopy(actor.state_dict()),deepcopy(optimizer.state_dict())
        shift = (policy(x)-old)/sigma
        ratio = ((eps-.5*shift)*shift).sum(1).exp()
        loss = -torch.minimum(adv*ratio,adv*ratio.clamp(1-clip,1+clip)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
        optimizer.step()
        with torch.no_grad():
            cand = .5*((policy(x)-old)/sigma).square().sum(1).mean().item()
        if not cand<=limit:
            actor.load_state_dict(saved[0])
            optimizer.load_state_dict(saved[1])
            if accepted: break
            optimizer.param_groups[0]['lr'] *= .65
            continue
        kl,accepted = cand,accepted+1
    fit(critic,vo,x,y,250)
    return accepted,kl


def main():
    n = 384
    torch.manual_seed(417706)
    first = setup(n*2)
    init = int(os.environ['START'])
    first.load_state_dict(torch.load(folder/f'step_{init}.pt',weights_only=True))
    branches = []
    for tag,lr,limit,clip in [('slow',2.5e-6,.005,.10),('fast',5e-6,.012,.18)]:
        m = deepcopy(first)
        c,vo,_ = restore()
        opt = torch.optim.Adam(m.parameters(),fused=True)
        state = torch.load(folder/f'step_training_{init}.pt',map_location='cpu',weights_only=True)
        c.load_state_dict(state['critic'])
        vo.load_state_dict(state['value_opt'])
        opt.load_state_dict(state['opt'])
        opt.param_groups[0]['lr'] = lr
        branches.append((m,c,opt,vo,limit,clip))
    models = [b[0] for b in branches]
    torch.manual_seed(417731)
    positions = Frontier()
    val = sample(150,torch.Generator().manual_seed(474409),n=n,core_m=.05,outer_m=.08)
    core = val.abs().amax(1)<=.05
    print('START',init,flush=True)
    # 到预留评测时间即停止，在已完成的轮次中挑选检查点。
    deadline = int(os.environ.get('END_EPOCH','9999999999'))
    for it in range(0,121):
        if it:
            xy = positions.draw(n)
            noise = torch.randn(360,n,15,device='cuda')*sigma
            d,ev = rollout(models,xy.repeat(2,1),noise.repeat(1,2,1),360)
            positions.observe(xy,ev.view(2,n,5)[:,:,4].float().mean(0))
            for j,(m,c,opt,vo,limit,clip) in enumerate(branches):
                part = slice(j*n,(j+1)*n)
                count,kl = update(m,c,opt,vo,d[:,part],noise,limit,clip)
                print('TRAIN',it,j,int(ev[part,-1].sum()),count,round(kl,6),opt.param_groups[0]['lr'],flush=True)
        stop = time.time()>=deadline
        if it%10==0 or stop:
            for tag,(m,c,opt,vo,_,_) in zip(['slow','fast'],branches):
                torch.save(m.state_dict(),folder/f'{tag}_{it}.pt')
                torch.save(dict(critic=c.state_dict(),opt=opt.state_dict(),value_opt=vo.state_dict(),
                           cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),iteration=init+it,
                           hist=positions.hist.cpu(),start=init,additional=it),folder/f'{tag}_training_{it}.pt')
            _,v = rollout(models,val.repeat(2,1),torch.zeros(400,2*n,15,device='cuda'),400)
            for tag,r in zip(['slow','fast'],v.chunk(2)):
                print('VALID',it,tag,r.sum(0).tolist(),int(r[core,-1].sum()),int(r[~core,-1].sum()),flush=True)
            torch.save((val.cpu(),v.cpu()),folder/f'long_valid_{it}.pt')
            if stop: break
    print('DONE',it,flush=True)


if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
