"""固定验证集选权重。独立种子全角度测试，逐样本保存结果。"""
import csv
import os
from yaw import run,torch,start,folder,pose,app,base,Student
from encoding import inputs

def select():
    ranks={'flat':[],'wave':[]}
    for f in folder.glob('validation_*.pt'):
        it=int(f.stem.split('_')[-1])
        if not it: continue
        xy,a,e,_=torch.load(f,weights_only=True)
        for mode,v in zip(ranks,e.chunk(2)):
            # 先要求零角度至少 47/48，再比较随机角度成功数，同分看正向困难区。
            ranks[mode].append((int(v[a==0,4].sum())>=47,int(v[a!=0,4].sum()),
                                int(v[(a>15)&(a<=30),4].sum()),it))
    labels=['raw','wave_0']
    for mode in ranks:
        print('PICK',mode,max(ranks[mode]),flush=True)
        labels.append(f'{mode}_{max(ranks[mode])[-1]}')
    return labels

@torch.no_grad()
def test():
    seed=int(os.environ.get('SEED',42401))
    labels=select()
    n=1152
    net=start(4*n)
    models=[net]
    for label in labels[1:]:
        m=Student().cuda().eval()
        m.load_state_dict(torch.load(folder/f'{label}.pt',map_location='cpu',weights_only=True))
        for k in ['scale','center','spread']:
            assert torch.equal(getattr(net,k),getattr(m,k))
        models.append(m)
    modes=[label.split('_')[0] for label in labels]
    run.features=lambda o,x:torch.cat([inputs(u,v,m) for u,v,m in zip(o.chunk(4),x.chunk(4),modes)])
    rng=torch.Generator().manual_seed(seed)
    xy=torch.rand(n,2,generator=rng)*.06-.03
    a=torch.rand(n,generator=rng)*360-180
    tasks=['circle']*768+['hard']*192+['zero']*192
    a[768:960]=torch.rand(192,generator=rng)*15+15
    a[960:]=0
    if seed==42402:
        tasks[960:]=['wide']*192
        xy[960:]*=5/3
        a[960:]=torch.rand(192,generator=rng)*360-180
    order=torch.randperm(n,generator=rng)
    pose(a[order].cuda().repeat(4))
    _,events=run.rollout(models,xy[order].cuda().repeat(4,1),torch.zeros(732,4*n,15,device='cuda'))
    result=events.cpu().view(4,n,5)[:,order.argsort()]
    with (folder/f'test_{seed}.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['model','test','id','x','y','yaw',*run.keys])
        for label,r in zip(labels,result):
            for i,flags in enumerate(r.int().tolist()):
                w.writerow([label,tasks[i],i,*xy[i].tolist(),a[i].item(),*flags])
            print('RESULT',label,[part.sum(0).tolist() for part in r.split([768,192,192])],flush=True)

if __name__=='__main__':
    try: test()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
