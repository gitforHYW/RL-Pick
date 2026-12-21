"""同一批新位置、全圈随机偏航、无动作噪声，比较各检查点。"""
import csv
from measure import *
from reward import gentle,terminal_score

def main():
    ids=[0,10,20,23,26]
    n=384
    base,meter=setup(n*len(ids))
    models=[]
    for it in ids:
        m=run.Student().cuda().eval()
        m.load_state_dict(torch.load(out/f'flat_{it}.pt',map_location='cpu',weights_only=True))
        models.append(m)
    _,x,a=positions(44981,[n,0,0,0])
    pose(a.repeat(len(ids)))
    d,e=run.rollout(models,x.repeat(len(ids),1),torch.zeros(732,n*len(ids),15,device='cuda'))
    z=meter.read(d)
    with (out/'test.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['it','x','y','yaw','success','gentle','h','xy_error','speed','vz','down','last','seen'])
        for it,v,r in zip(ids,e.chunk(len(ids)),z.chunk(len(ids))):
            ok=v[:,4]
            good=gentle(r)&ok
            print('TEST',it,int(ok.sum()),int(good.sum()),float((terminal_score(r)*ok).mean()),r[ok,:5].median(0).values.tolist(),flush=True)
            for row in torch.cat([x,a[:,None],ok[:,None],good[:,None],r],1).cpu().tolist():
                w.writerow([it,*row])

if __name__=='__main__':
    try: main()
    finally: app.close()
