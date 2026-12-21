"""成对对比逐步 PPO 和回合级参数探索。两条路线只用稳定放置奖励，验证用确定性 Actor。"""
from probe import setup, app, folder, source, torch, sample
from latent import collect
from run import sigma, rollout, root
from continue_mc import improve
from optimize import deepcopy, fit, nn


def restore():
    state = torch.load(root/'lr186/double_training_206.pt',map_location='cpu',weights_only=True)
    critic = nn.Sequential(nn.Linear(91,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),
                           nn.Linear(256,128),nn.ELU(),nn.Linear(128,2)).cuda()
    critic.load_state_dict(state['critic'])
    vo = torch.optim.Adam(critic.parameters(),fused=True)
    vo.load_state_dict(state['value_opt'])
    return critic,vo,state['opt']


def episode_update(model,basis,noise,xy,event,scale):
    # 同一位置跑两次，第一层用相反扰动。只比较这两条的最终成败，消除位置难度影响。
    # 以两个位置通道及常数项为输入，输出 24 个探索方向的归一化均值变化。
    ret = event[:,4].float()
    diff = ret - ret.roll(len(ret)//2)
    active = diff.ne(0)
    if not active.any(): return 0,0.
    advantage = diff[active]
    pos = ((xy/.03-model.center[-2:])/model.spread[-2:]).clamp(-6,6)
    x = torch.cat([pos/3,torch.ones_like(pos[:,:1])],1)
    delta = torch.zeros((3,noise.shape[1]),device='cuda',requires_grad=True)
    optimizer = torch.optim.Adam([delta],lr=.025)
    # PPO 高斯似然比，旧均值为原策略，标准差由探索规模决定。
    for _ in range(6):
        before = delta.detach().clone()
        mu = x[active] @ delta
        ratio = (mu*noise[active]-.5*mu.square()).sum(1).exp()
        loss = -torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            if .5*(x@delta).square().sum(1).mean() > .08:
                delta.copy_(before)
                break
    with torch.no_grad():
        # 将更新直接写入原有第一层的两列及偏置。部署时无需额外模块或历史标志。
        change = (basis @ delta.T)*scale
        model.actor[0].weight[:,-2:] += change[:,:2]/3
        model.actor[0].bias += change[:,2]
        kl = float(.5*(x@delta).square().sum(1).mean())
    return int(active.sum())//2,kl


def evaluate(models,xy,it):
    n=len(xy)
    _,ev = rollout(models,xy.repeat(len(models),1),torch.zeros(400,n*len(models),15,device='cuda'),400)
    core = xy.abs().amax(1)<=.05
    for label,r in zip(['step','episode'],ev.chunk(len(models))):
        print('VALID',it,label,r.sum(0).tolist(),int(r[core,-1].sum()),int(r[~core,-1].sum()),flush=True)
    torch.save((xy.cpu(),ev.cpu()),folder/f'valid_{it}.pt')


def main(scale):
    n=512
    torch.manual_seed(4169)
    model = setup(n*2)
    second = deepcopy(model)
    basis = torch.load(folder/'basis.pt',weights_only=True).cuda()
    critic,vo,opt_state = restore()
    opt = torch.optim.Adam(model.parameters(),fused=True)
    opt.load_state_dict(opt_state)
    torch.manual_seed(41722)
    val = sample(200,torch.Generator().manual_seed(473309),n=n,core_m=.05,outer_m=.08)
    if not (folder/"valid_206.pt").exists(): evaluate([model,second],val,206)
    for it in range(207,237):
        # 内外分区随机，避免将采样预算集中在很少获得成功的最远四角。
        half = sample(60,n=n//2,core_m=.05,outer_m=.08)
        xy = half.repeat(2,1)
        eps = torch.randn(400,n//2,15,device='cuda')*sigma
        white = torch.cat([eps,-eps],1)
        q = torch.randn(n//2,basis.shape[1],device='cuda')
        q = torch.cat([q,-q])
        shift = scale*(q@basis.T)
        rows,events = collect([model,second],xy.repeat(2,1),
                           torch.cat([white,torch.zeros_like(white)],1),
                           torch.cat([torch.zeros_like(shift),shift]))
        x,y,count,kl = improve(model,opt,critic,rows[:,:n],white)
        fit(critic,vo,x,y,300)
        pairs,pkl = episode_update(second,basis,q,xy,events[n:],scale)
        print('TRAIN',it,events.view(2,n,5).sum(1).tolist(),count,kl,pairs,pkl,flush=True)
        if (it-206)%10==0:
            for label,actor in zip(['step','episode'],[model,second]):
                torch.save(actor.state_dict(),folder/f'{label}_{it}.pt')
            torch.save(dict(critic=critic.state_dict(),opt=opt.state_dict(),value_opt=vo.state_dict(),
                            cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),iteration=it),
                       folder/f'step_training_{it}.pt')
            evaluate([model,second],val,it)


if __name__=='__main__':
    import os
    try: main(float(os.environ['EPISODE_STD']))
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
