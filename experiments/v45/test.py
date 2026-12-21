"""指定纯 Actor 的配对盲测。每回合从标准姿态开始，禁用快照、扰动和参数投影。"""
import os,csv
from search import *
@torch.no_grad()
def evaluate():
    ids=list(map(int,os.environ['IDS'].split(',')))
    seed=int(os.environ.get('SEED','45711'))
    n=int(os.environ.get('COUNT','768'))
    size=n*len(ids)
    original,meter=setup(size)
    models=[]
    for it in ids:
        if it==0: models.append(original); continue
        m=run.Student().cuda().eval()
        m.load_state_dict(torch.load(out/f'flat_{it}.pt',map_location='cpu',weights_only=True))
        models.append(m)
    # 一半测试精细放置的训练范围，另一半检查位置泛化是否退化。
    w,x,a=positions(seed,[n//2,n//4,0,n//4])
    pose(a.repeat(len(ids)))
    d,events=run.rollout(models,x.repeat(len(ids),1),torch.zeros(732,size,15,device='cuda'))
    z=meter.read(d)
    # 另算完全脱手的第一帧，检验是否在丢失对捏后又被其它手指推动。
    frames=torch.stack(meter.frames)
    first=frames[:,:,5].argmax(0)
    free=frames[first,torch.arange(size,device='cuda'),1:5]
    # 首次在盒内距底面 5 mm 内之前一个控制步，避免用触底后的低速代替接近速度。
    times=torch.arange(len(d),device='cuda')[:,None]
    near=(frames[:,:,1]<=.005)&(times>=d[:,:,108].argmax(0)[None,:])&d[:,:,-1].bool()
    before=(near.int().argmax(0)-1).clamp_min(0)
    approach=frames[before,torch.arange(size,device='cuda'),3:5]
    approach[~near.any(0)]=float('nan')
    data=torch.cat((events,z,gentle(z)[:,None]&events[:,4:5],free,approach),1).reshape(len(ids),n,-1)
    with (out/f'test_{seed}.csv').open('w') as f:
        wr=csv.writer(f)
        wr.writerow(['it','mm','x','y','yaw',*run.keys,'height','error','speed','vz','descent','time','seen','gentle','free_height','free_error','free_speed','free_vz','approach_v','approach_vz'])
        for it,rows in zip(ids,data):
            for row in torch.cat((w[:,None],x,a[:,None],rows),1).cpu().tolist(): wr.writerow([it,*row])
            for width in (30,50,80):
                t=rows[w==width]
                ok=t[:,4].bool()
                print('TEST',it,width,len(t),t[:,:5].sum(0).int().tolist(),int(t[:,12].sum()),[round(float(i),4) for i in t[ok,5:].median(0).values],flush=True)
if __name__=='__main__':
    try: evaluate()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
