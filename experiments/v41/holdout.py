"""每条训练路线只按固定验证集选一次，然后在同一批全新位置无噪声复测。"""
import csv
import os
import run
from probe import app, setup, folder, source, torch, Student, keys


def choose():
    candidates = sorted(folder.glob('long_valid_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
    ranks = {'slow':[], 'fast':[]}
    for path in candidates:
        it = int(path.stem.split('_')[-1])
        if not it: continue
        xy,events = torch.load(path,weights_only=True,map_location='cpu')
        core = xy.abs().amax(1)<=.05
        for label,ev in zip(ranks,events.chunk(2)):
            # 首先比较整体放置，持平时优先保留核心区，然后看抬升数。
            ranks[label].append((int(ev[:,4].sum()),int(ev[core,4].sum()),int(ev[:,1].sum()),it))
    for label,values in ranks.items():
        print('SELECTION',label,max(values),flush=True)
    return [source]+[folder/f'{label}_{max(values)[3]}.pt' for label,values in ranks.items()]


@torch.no_grad()
def evaluate():
    paths = choose()
    # 可替换抽样种子复验，单独保存每次结果。
    seed = int(os.environ.get('TEST_SEED', '412217'))
    suffix = '' if seed == 412217 else f'_{seed}'
    (folder/f'selected{suffix}.txt').write_text('\n'.join(str(p) for p in paths))
    # 用独立随机数流，固定四个范围。三组模型不共享动作或接触数据。
    rng = torch.Generator().manual_seed(seed)
    widths = torch.repeat_interleave(torch.tensor([80,50,30,120]),torch.tensor([1024,256,128,128]))
    xy = (torch.rand(len(widths),2,generator=rng)*2-1)*widths[:,None]/1000
    order = torch.randperm(len(xy),generator=rng)
    model = setup(len(xy)*len(paths))
    models = [model]
    for path in paths[1:]:
        m = Student().cuda().eval()
        m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        assert all(torch.equal(getattr(model,k),getattr(m,k)) for k in ['scale','center','spread'])
        models.append(m)
    _,ev = run.rollout(models,xy[order].cuda().repeat(len(paths),1),torch.zeros(732,run.n,15,device='cuda'))
    result = ev.cpu().view(len(models),len(xy),5)[:,order.argsort()]
    with (folder/f'holdout{suffix}.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['checkpoint','range_mm','id','dx','dy',*keys])
        for p,r in zip(paths,result):
            for i,(pt,e) in enumerate(zip(xy.tolist(),r.int().tolist())):
                w.writerow([p.stem,int(widths[i]),i,*pt,*e])
    for key,mask in [('3cm',widths==30),('5cm',widths==50),('8cm',widths==80),
                     ('ring',(widths==80)&(xy.abs().amax(1)>.05)),('12cm',widths==120)]:
        r = result[:,mask]
        print('TEST',key,int(mask.sum()),r.sum(1).tolist(),flush=True)
        for j in [1,2]:
            print('paired',j,int((~r[0]&r[j])[:,-1].sum()),int((r[0]&~r[j])[:,-1].sum()),flush=True)


if __name__=='__main__':
    try: evaluate()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
