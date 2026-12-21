"""固定每行相同的 X 位置扫描 Y，区分完全没有对捏、保持不足和拿起后失败。"""
import csv
import run
from probe import setup, torch, app, folder


@torch.no_grad()
def scan():
    # 每个横截面使用 128 个等间距的 X，避开左右边界端点。
    ys = torch.arange(-80,81,5,device='cuda')
    xs = torch.linspace(-79.375,79.375,128,device='cuda')
    xy = torch.cartesian_prod(ys.float(),xs).flip(1)/1000
    actor = setup(len(xy))
    actor.load_state_dict(torch.load(folder/'fast_120.pt',map_location='cpu',weights_only=True))
    env = run.env
    env.starts[2][0,:,:2] = run.origin + xy
    live = torch.ones_like(env.lifted)
    env.reset_done(live)
    obs = env.initial_obs.clone()
    names = ['pinch_contact','grasped','lifted','success']
    events = live.new_zeros(len(xy),len(names))
    for _ in range(732):
        # 每个环境只计第一回合。所有动作均为网络直接输出，诊断量只读。
        obs,_,term,timeout,info = env.step(actor(run.features(obs,xy)))
        events |= torch.stack([info[name] for name in names],1).bool() & live[:,None]
        live &= ~(term|timeout)
        if not live.any(): break
    with (folder/'y_scan.csv').open('w') as out:
        writer = csv.writer(out)
        writer.writerow(['y_mm','n',*names])
        for y,counts in zip(ys.tolist(),events.view(-1,len(xs),len(names)).sum(1).tolist()):
            writer.writerow([y,len(xs),*counts])


if __name__=='__main__':
    try: scan()
    finally: app.close()
