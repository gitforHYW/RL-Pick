"""第一阶段位置课程。只扩大方块的 XY 采样范围，保留 V40 原本的终局奖励。"""
from level1_paths import paths
import run
from run import app, torch, Student, ForwardLiftEnv, root, sigma, rollout
from optimize import fit, nn
from continue_mc import improve, n

from functools import partial
from position_sampling import sample


def main(start, stop, src, out, core_m=.03, outer_m=.05):
    out.mkdir(exist_ok=True)
    draw = partial(sample, n=n, core_m=core_m, outer_m=outer_m)
    actor = Student().cuda()
    actor.load_state_dict(torch.load(src/f'final_mc_{start}.pt',map_location='cpu',weights_only=True))
    state = torch.load(src/f'training_{start}.pt',map_location='cpu',weights_only=True)
    assert state['iteration']==start
    critic = nn.Sequential(nn.Linear(91,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),
                           nn.Linear(256,128),nn.ELU(),nn.Linear(128,2)).cuda()
    critic.load_state_dict(state['critic'])
    opt = torch.optim.Adam(actor.parameters(),fused=True)
    value_opt = torch.optim.Adam(critic.parameters(),fused=True)
    opt.load_state_dict(state['opt'])
    value_opt.load_state_dict(state['value_opt'])
    run.n = n
    run.env = env = ForwardLiftEnv(n,max_steps=180,render=False,training=False,place=True,
                                  device=torch.device('cuda'),fixed_box_offset=(.0375,.020))
    env.reset()
    run.origin = env.starts[2][0,:,:2].clone()
    env.action_scale = actor.scale.clone()
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'])
    # 验证按面积分配，固定验证点，避免每次比较时改变难度。
    val = draw(round(n*(core_m/outer_m)**2),torch.Generator().manual_seed(46199))
    inside = val.abs().amax(1)<=core_m
    print('RESTORED',state['iteration'],'LR',opt.param_groups[0]['lr'],'core/ring',77,179,flush=True)
    best = (-1,-1)
    for it in range(start,stop+1):
        if it > start:
            xy = draw(77)
            noise = torch.randn(400,n,15,device='cuda')*sigma
            rows, ev = rollout([actor],xy,noise,400)
            x,y,count,kl = improve(actor,opt,critic,rows,noise)
            fit(critic,value_opt,x,y,300)
            print('TRAIN',it,ev.sum(0).tolist(),'updates',count,'KL',kl,flush=True)
            torch.save(actor.state_dict(),out/f'final_mc_{it}.pt')
            torch.save(dict(critic=critic.state_dict(),opt=opt.state_dict(),value_opt=value_opt.state_dict(),
                            cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),iteration=it),
                       out/f'training_{it}.pt')
        if (it-start)%5 == 0:
            _,result = rollout([actor],val,torch.zeros(400,n,15,device='cuda'),400)
            scores = result.sum(0).tolist()
            print('VALID',it,scores,'core',result[inside,-1].sum().item(),'ring',result[~inside,-1].sum().item(),flush=True)
            torch.save((val.cpu(),result.cpu()),out/f'valid_{it}.pt')
            if it>start and (scores[-1],scores[0]) > best:
                best = scores[-1],scores[0]
                selected = it
    (out/'selected.txt').write_text(str(selected))
    print('SELECTED',selected,flush=True)


if __name__ == '__main__':
    try: main(*paths(root))
    finally: app.close()
