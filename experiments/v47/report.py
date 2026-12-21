"""从完整轨迹核对释放速度和撤离末段稳定性。"""
import torch
from pathlib import Path
for label in ('base','25','b30','final'):
    file=Path(f'logs/v47/test_{label}.pt')
    if not file.exists():continue
    w,x,a,o,r,late,clean,last,seq,traj=torch.load(file,weights_only=True,map_location='cpu')
    idx=torch.arange(len(w))
    mask=r[:,1].bool()
    win=r[:,0].bool()
    end=r[:,10]>=60
    initial=traj[traj[:,:,7].argmax(0),idx]
    travel=(seq[1:,:,11:]-seq[:-1,:,11:]).norm(dim=2)
    dist=travel.gather(0,(last[None,:]-torch.arange(1,16)[:,None]).clamp_min(0)).sum(0)
    print(label,'completed',int(end.sum()),'touch after stable',int(((seq[1:,:,7].diff(dim=0)>0)&seq[1:-1,:,0].bool()&(torch.arange(2,len(seq))[:,None]<=last)).any(0).sum()))
    for tag,v in [('speed',o[win,10]),('height',o[win,9]*1000),('release_speed',initial[mask,3:6].norm(dim=1)),('cube',r[mask,3]*1000),('last500',dist[end]*1000)]:
        print(tag,torch.quantile(v,torch.tensor([.5,.9])).numpy().round(4))
