"""从第 6 轮 final_mc 继续 20 轮。各轮保存 Actor、Critic、优化器和随机状态。"""
import run
from run import app, torch, Student, ForwardLiftEnv, root, sigma, rollout
from optimize import targets, fit, nn, deepcopy

out = root/'continuation'
out.mkdir(exist_ok=True)
n = 256


def improve(actor, optimizer, critic, rows, noise):
    # 只读取稳定放置的折扣回报。Critic 第二列保留旧数据接口，不能进入优势。
    valid = rows[:, :, -1].bool()
    _, returns = targets(rows)
    batch = rows[valid]
    x, old = batch[:, :91], batch[:, 91:106]
    eps = noise[:len(rows)][valid] / sigma
    y = returns[valid]
    with torch.no_grad():
        adv = y[:, 0] - critic(x)[:, 0]
        adv = (adv - adv.mean()) / adv.std().clamp_min(.001)
    policy = actor.actor[:-1]
    accepted, kl = 0, 0.
    for _ in range(6):
        # 超过 KL 上限时连同 Adam 的一阶、二阶矩一起回滚。
        prior = deepcopy(actor.state_dict()), deepcopy(optimizer.state_dict())
        shift = (policy(x) - old) / sigma
        ratio = (eps*shift - .5*shift.square()).sum(1).exp()
        loss = -torch.minimum(adv*ratio, adv*ratio.clamp(.9, 1.1)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        optimizer.step()
        with torch.no_grad():
            candidate = .5*((policy(x)-old)/sigma).square().sum(1).mean().item()
        if not candidate <= .005:
            actor.load_state_dict(prior[0])
            optimizer.load_state_dict(prior[1])
            if accepted:
                break
            optimizer.param_groups[0]['lr'] *= .5
            continue
        accepted += 1
        kl = candidate
    return x, y, accepted, kl


def main():
    torch.manual_seed(402600)
    actor = Student().cuda()
    actor.load_state_dict(torch.load(root/'final_mc_6.pt',weights_only=True))
    critic = nn.Sequential(nn.Linear(91,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),
                           nn.Linear(256,128),nn.ELU(),nn.Linear(128,2)).cuda()
    critic.load_state_dict(torch.load(root/'critic_6.pt',weights_only=True))
    # 原检查点没有优化器历史，使用此前稳定的学习率重新建立 Adam。
    opt = torch.optim.Adam(actor.parameters(),lr=1.25e-6,fused=True)
    value_opt = torch.optim.Adam(critic.parameters(),lr=.0003,fused=True)
    run.n = n
    run.env = env = ForwardLiftEnv(n,max_steps=180,render=False,training=False,place=True,
                                    device=torch.device('cuda'),fixed_box_offset=(.0375,.020))
    env.reset()
    run.origin = env.starts[2][0,:,:2].clone()
    env.action_scale = actor.scale.clone()
    val = torch.rand(n,2,generator=torch.Generator().manual_seed(40772)).cuda()*.06-.03
    best = (-1,-1)
    for it in range(6,27):
        if it > 6:
            xy = torch.rand(n,2,device='cuda')*.06-.03
            noise = torch.randn(400,n,15,device='cuda')*sigma
            rows, ev = rollout([actor],xy,noise,400)
            x,y,count,kl = improve(actor,opt,critic,rows,noise)
            fit(critic,value_opt,x,y,300)
            print('TRAIN',it,ev.sum(0).tolist(),'updates',count,'KL',kl,flush=True)
            torch.save(actor.state_dict(),out/f'final_mc_{it}.pt')
            torch.save(dict(critic=critic.state_dict(),opt=opt.state_dict(),value_opt=value_opt.state_dict(),
                            cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),iteration=it),
                       out/f'training_{it}.pt')
        if (it-6)%5 == 0:
            # 用相同位置，无噪声筛选。最后独立测试恢复完整的 732 步。
            _, result = rollout([actor],val,torch.zeros(400,n,15,device='cuda'),400)
            scores = result.sum(0).tolist()
            print('VALID',it,scores,flush=True)
            torch.save((val.cpu(),result.cpu()),out/f'valid_{it}.pt')
            if it>6 and (scores[-1],scores[0]) > best:
                best = scores[-1],scores[0]
                selected = it
    (out/'selected.txt').write_text(str(selected))
    print('SELECTED',selected,flush=True)


if __name__ == '__main__':
    try: main()
    finally: app.close()
