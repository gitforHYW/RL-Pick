"""对相同的物理起点进行配对统计。"""
import sys
import torch
from pathlib import Path
out=Path("logs/v48")
def data(tag):
    w,x,a,o,r,late,clean,last,seq,traj=torch.load(out/f'test_{tag}_path.pt' if 'smooth' in sys.argv else out/f'test_{tag}_paired.pt' if '48' in sys.argv else out/f'test_{tag}.pt',weights_only=True,map_location='cpu')
    # 首次放稳之后的实际接触次数，只计回合结束前的帧。
    hit=seq[1:,:,7]>seq[:-1,:,7]
    live=torch.arange(1,len(seq))[:,None]<=last
    after=(hit&live&seq[:-1,:,0].bool()).any(0)
    return w,x,a,torch.stack([r[:,0],o[:,4],o[:,5],clean,after,r[:,1],r[:,2],late,o[:,1]],1)
w,x,a,b=data('base')
wf,xf,af,f=data('smooth' if 'smooth' in sys.argv else '48' if '48' in sys.argv else 'final')
assert torch.equal(w,wf) and torch.equal(x,xf) and torch.equal(a,af)
print('稳定放置 有序 轻放 严格撤离 稳定后再碰 释放 松手后碰 迟碰 高抬')
for label,m in [('专项',w==15),('中心',w==30),('中等',w==50),('大范围',w==80),
                ('外围',(w==80)&(x.abs().amax(1)>.05)),('正Y',(w==80)&(x[:,1]>.05)),
                ('负Y',(w==80)&(x[:,1]<-.05)),('全角度',w!=15)]:
    d=f[m,0]-b[m,0]
    print(label,len(d),b[m].sum(0).int().tolist(),f[m].sum(0).int().tolist(),
          '变化和约95%误差',round(float(d.mean()*100),2),round(float(196*d.std()/len(d)**.5),2),
          '新增丢失',int((d>0).sum()),int((d<0).sum()))
