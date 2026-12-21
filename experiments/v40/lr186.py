"""第 186 轮分叉，固定训练预算，测试两倍 Actor 学习率。"""
import run
from run import app, torch, Student, ForwardLiftEnv, root, sigma, rollout
from optimize import fit, nn
from continue_mc import improve, n
from position_sampling import sample

src = root/'level2_196'
out = root/'lr186'


def branch(factor):
    # 两次单独读取，避免共享 Adam 的动量及计数。
    actor = Student().cuda()
    actor.load_state_dict(torch.load(src/'final_mc_186.pt',map_location='cpu',weights_only=True))
    state = torch.load(src/'training_186.pt',map_location='cpu',weights_only=True)
    assert state['iteration']==186
    critic = nn.Sequential(nn.Linear(91,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),
                           nn.Linear(256,128),nn.ELU(),nn.Linear(128,2)).cuda()
    critic.load_state_dict(state['critic'])
    opt = torch.optim.Adam(actor.parameters(),fused=True)
    vo = torch.optim.Adam(critic.parameters(),fused=True)
    opt.load_state_dict(state['opt'])
    vo.load_state_dict(state['value_opt'])
    opt.param_groups[0]['lr'] *= factor
    return actor,critic,opt,vo


def main():
    torch.manual_seed(418602)
    branches = [branch(1),branch(2)]
    models = [b[0] for b in branches]
    run.n = 2*n
    run.env = env = ForwardLiftEnv(run.n,max_steps=180,render=False,training=False,place=True,
                                    device=torch.device('cuda'),fixed_box_offset=(.0375,.020))
    env.reset()
    run.origin = env.starts[2][0,:,:2].clone()
    env.action_scale = models[0].scale.clone()
    torch.manual_seed(418610)
    # 与原课程一样，每组 77 个中心位置和 179 个外圈位置。
    val = sample(100,torch.Generator().manual_seed(46199),core_m=.05,outer_m=.08)
    inner = val.abs().amax(1)<=.05
    for it in range(187,207):
        xy = sample(77,core_m=.05,outer_m=.08)
        noise = torch.randn(400,n,15,device='cuda')*sigma
        data,ev = rollout(models,xy.repeat(2,1),noise.repeat(1,2,1),400)
        initial = torch.cuda.get_rng_state()
        for j,(actor,critic,opt,vo) in enumerate(branches):
            # 两组同步尝试相同噪声。对于长度不同的有效轨迹，分别计算策略梯度。
            torch.cuda.set_rng_state(initial)
            group = slice(j*n,(j+1)*n)
            x,y,count,kl = improve(actor,opt,critic,data[:,group],noise)
            fit(critic,vo,x,y,300)
            tag = 'base' if j==0 else 'double'
            print('TRAIN',it,tag,opt.param_groups[0]['lr'],count,kl,ev[group].sum(0).tolist(),flush=True)
            if it%5==1:
                torch.save(actor.state_dict(),out/f'{tag}_{it}.pt')
                torch.save(dict(critic=critic.state_dict(),opt=opt.state_dict(),value_opt=vo.state_dict(),
                            cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),iteration=it),
                           out/f'{tag}_training_{it}.pt')
        if it%5==1:
            _,v = rollout(models,val.repeat(2,1),torch.zeros(400,n*2,15,device='cuda'),400)
            for tag,r in zip(('base','double'),v.chunk(2)):
                print('VALID',it,tag,r.sum(0).tolist(),'core',int(r[inner,-1].sum()),'ring',int(r[~inner,-1].sum()),flush=True)
            torch.save((val.cpu(),v.cpu()),out/f'valid_{it}.pt')
    print('DONE',flush=True)


if __name__ == '__main__':
    try: main()
    finally: app.close()
