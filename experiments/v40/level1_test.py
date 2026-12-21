"""从旧测试记录读取完全相同的 XY 偏移，比较上一轮与课程选出的权重。"""
import csv
from level1_paths import paths
import run
from run import app, torch, Student, ForwardLiftEnv, root, rollout, keys


def main():
    _, _, src, out = paths(root)
    selected = int((out/'selected.txt').read_text())
    with (src/'position_test.csv').open() as f:
        records = [r for r in csv.DictReader(f) if int(r['range_mm']) in (30,50)]
    xy = torch.tensor([[float(r['dx_m']),float(r['dy_m'])] for r in records])
    old = torch.tensor([[int(r[k]) for k in keys] for r in records],dtype=torch.bool)
    run.n = n = len(records)
    assert n==2048
    order = torch.randperm(n,generator=torch.Generator().manual_seed(407451))
    actor = Student().cuda().eval()
    actor.load_state_dict(torch.load(out/f'final_mc_{selected}.pt',weights_only=True))
    run.env = env = ForwardLiftEnv(n,max_steps=180,render=False,training=False,place=True,
                                   device=torch.device('cuda'),fixed_box_offset=(.0375,.020))
    env.reset()
    run.origin = env.starts[2][0,:,:2].clone()
    env.action_scale = actor.scale.clone()
    _,events = rollout([actor],xy[order].cuda(),torch.zeros(732,n,15,device='cuda'))
    events = events.cpu()[order.argsort()]
    core = torch.tensor([int(r['range_mm'])==30 for r in records])
    outer = xy.abs().amax(1)>.03
    for name,mask in [('3cm',core),('5cm',~core),('ring',outer)]:
        a,b = old[mask],events[mask]
        print('TEST',name,len(a),a.sum(0).tolist(),b.sum(0).tolist(),
              'gains/losses',int((~a&b)[:,-1].sum()),int((a&~b)[:,-1].sum()),flush=True)
    with (out/'position_test.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['range_mm','pair','dx_m','dy_m',*keys])
        for r,ev in zip(records,events.int().tolist()):
            writer.writerow([r['range_mm'],r['pair'],r['dx_m'],r['dy_m'],*ev])


try: main()
finally: app.close()
