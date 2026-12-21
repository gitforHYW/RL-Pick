"""独立首回合测评。原检查点与两组末轮检查点的坐标完全配对。"""
import csv
import os
import run
from run import app, torch, Student, ForwardLiftEnv, rollout, keys
from lr186 import out, src


@torch.no_grad()
def test():
    paths = [src/'final_mc_186.pt',out/'base_206.pt',out/'double_206.pt']
    extra = bool(os.getenv('EVAL_PEAK'))
    if extra:
        paths = [out/'double_201.pt']
    models = []
    for path in paths:
        model = Student().cuda().eval()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        models.append(model)
    rng = torch.Generator().manual_seed(418699)
    # 独立产生 1024 个 ±8 cm 位置和 256 个 ±5 cm 保持能力测试位置。
    xy = torch.cat([(torch.rand(k,2,generator=rng)*2-1)*r for k,r in [(1024,.08),(256,.05)]])
    order = torch.randperm(len(xy),generator=rng)
    run.n = len(xy)*len(paths)
    run.env = env = ForwardLiftEnv(run.n,max_steps=180,render=False,training=False,place=True,
                                    device=torch.device('cuda'),fixed_box_offset=(.0375,.020))
    env.reset()
    run.origin = env.starts[2][0,:,:2].clone()
    env.action_scale = models[0].scale.clone()
    _,ev = rollout(models,xy[order].cuda().repeat(len(paths),1),torch.zeros(732,run.n,15,device='cuda'))
    events = ev.cpu().view(len(paths),len(xy),5)[:,order.argsort()]
    with (out/('peak.csv' if extra else 'results.csv')).open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['model','range_mm','pair','dx','dy',*keys])
        for path,res in zip(paths,events):
            for i,(p,e) in enumerate(zip(xy.tolist(),res.int().tolist())):
                writer.writerow([path.stem,80 if i<1024 else 50,i,*p,*e])
    full = torch.arange(len(xy))<1024
    for key,mask in [('8cm',full),('ring',full&(xy.abs().amax(1)>.05)),('5cm',~full)]:
        s = events[:,mask]
        print('TEST',key,int(mask.sum()),s.sum(1).tolist(),flush=True)
        if extra: continue
        for j in (0,1):
            print('paired_vs',j,'gain/loss',int((~s[j]&s[2])[:,-1].sum()),int((s[j]&~s[2])[:,-1].sum()),flush=True)


if __name__ == '__main__':
    try: test()
    finally: app.close()
