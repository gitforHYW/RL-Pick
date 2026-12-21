"""在相同初始位置及高斯随机数上比较无噪声、四组逐步噪声和两组持续探索。"""
import run
from run import app, torch, Student, ForwardLiftEnv, root, rollout, keys
from position_sampling import sample

folder = root.parent/'v41'
source = root/'lr186/double_206.pt'


def setup(n):
    actor = Student().cuda().eval()
    actor.load_state_dict(torch.load(source,map_location='cpu',weights_only=True))
    run.n = n
    run.env = env = ForwardLiftEnv(n,max_steps=180,render=False,training=False,place=True,
                                    device=torch.device('cuda'),fixed_box_offset=(.0375,.020))
    env.reset()
    run.origin = env.starts[2][0,:,:2].clone()
    env.action_scale = actor.scale.clone()
    return actor


def main():
    torch.manual_seed(41101)
    k = 512
    model = setup(k*7)
    xy = sample(144,torch.Generator().manual_seed(41199),n=k,core_m=.05,outer_m=.08)
    g = torch.Generator(device='cuda').manual_seed(41131)
    z = torch.randn(400,k,15,device='cuda',generator=g)
    scales = torch.tensor([[.015,.015,.030],[.030,.015,.030],[.015,.015,.060],[.030,.030,.060]],device='cuda')
    std = scales.repeat_interleave(torch.tensor([3,3,9],device='cuda'),dim=1)
    draws = [torch.zeros_like(z)]+[z*s for s in std]
    # 探索对照 E/F 将同一平移扰动保持 20 步和整回合，观察能否跨过局部失败区域。
    for length,scale in [(20,.03),(400,.01)]:
        eps = z*std[0]
        eps[:,:,:3] = z[::length,:,:3].repeat_interleave(length,dim=0)*scale
        draws.append(eps)
    order = torch.randperm(k*7,device='cuda')
    _, ev = rollout([model],xy.repeat(7,1)[order],torch.cat(draws,1)[:,order],400)
    res = ev[order.argsort()].reshape(7,k,5).cpu()
    torch.save((xy.cpu(),res),folder/'probe.pt')
    for name,mask in [('core',xy.abs().amax(1)<=.05),('ring',xy.abs().amax(1)>.05)]:
        v=res[:,mask.cpu()]
        for tag,events in zip('0ABCDEF',v):
            print(name,tag,events.sum(0).tolist(),'gains',(~v[0]&events).sum(0).tolist(),
                  'lost',(v[0]&~events).sum(0).tolist(),flush=True)


if __name__=='__main__':
    try: main()
    finally: app.close()
