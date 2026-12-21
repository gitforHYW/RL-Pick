"""从独立测试的逐帧路径生成可复核统计。以共同成功的样本画图，成功率分母保留所有尝试。"""
import csv,torch
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path('logs/v46')
ids,width,x,a,trace,results=torch.load(out/'result_46777.pt',weights_only=True,map_location='cpu')
batch=len(width)
mask=(width==30).numpy()
for v in results.chunk(len(ids)):
    mask&=v[:,0].bool().numpy()
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
with (out/'stats.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['model','mm','n','placed','raised','aligned','carried','ordered','gentle','h_at_60','last40_xy','release_h','speed','center_error','drift_ordered','h_aligned_ordered','down_ordered','gap3','last40_n'])
    for name,v,path,color in zip(ids,results.chunk(len(ids)),trace.chunk(len(ids),1),['#b95c33','#5a74ad','#008471','#704173']):
        path=path.numpy()
        v=v.numpy()
        tr=[]
        extra=np.full((batch,3),np.nan)
        for j in np.flatnonzero(v[:,0]):
            p=path[:,j]
            xy=p[:,:2]*1000
            h=p[:,2]*1000
            end=np.flatnonzero(p[:,6])[-1]
            dist=np.linalg.norm(xy,axis=1)
            enter=np.flatnonzero((dist<=60)&(p[:,6]>0))
            if len(enter):extra[j,0]=h[enter[0]]
            before=np.flatnonzero(h[:end]>=h[end]+40)
            if len(before):
                b=before[-1]
                loc=xy[b]+(xy[b+1]-xy[b])*(h[b]-h[end]-40)/(h[b]-h[b+1])
                extra[j,1]=np.linalg.norm(loc-xy[end])
            if v[j,4]:
                beg=np.flatnonzero((dist<=50)&(p[:,6]>0)&(h>=75)&(np.linalg.norm(p[:,3:5],axis=1)<=.2))[0]
                extra[j,2]=(np.convolve(1-p[beg:end+1,6],np.ones(3),'valid')>=3).any()
            if mask[j] and end>=140:
                tr.append(np.stack([dist,h,np.linalg.norm(p[:,3:5],axis=1)],1)[end-140:end+1])
        for mm in [30,50,80]:
            k=width.numpy()==mm
            win=k&(v[:,0]>0)
            ok=k&(v[:,4]>0)
            def med(z): return round(float(np.nanmedian(z)),3) if np.isfinite(z).any() else '-'
            line=[name,mm,int(k.sum()),*v[k,:6].sum(0).astype(int),med(extra[win,0]),med(extra[win,1]),med(v[win,9]*1000),med(v[win,10]),med(v[win,11]*1000),med(v[ok,7]*1000),med(v[ok,6]*1000),med(v[ok,8]*1000),np.nansum(extra[ok,2]),np.isfinite(extra[win,1]).sum()]
            print(*line)
            w.writerow(line)
        if name=='58':continue
        line=np.median(tr,axis=0)
        label={'V43':'V43','V45':'V45','46':'V46'}[name]
        axes[0].plot(line[:,0],line[:,1],color=color,label=label,lw=2.6)
        axes[0].scatter(*line[-1,:2],color=color,s=38)
        axes[1].plot(np.arange(-140,1)/30,line[:,2],color=color,lw=2.2,label=label)
axes[0].axhline(52,color='grey',ls='--',label='盒沿')
axes[0].axvline(50,color='grey',ls=':',label='对准边界')
axes[0].invert_xaxis()
axes[0].set(title='方块路径 · 圆点为最后有效对捏',xlabel='距盒心的水平距离 (mm)，向右靠近',ylabel='底面相对盒底高度 (mm)')
axes[1].set(title='松手前的水平速度',xlabel='距最后有效对捏的时间 (s)',ylabel='水平速度 (m/s)')
for ax in axes:
    ax.legend(fontsize=9,frameon=False)
    ax.grid(alpha=.2)
fig.suptitle(f'±3 cm 独立复测 · 四组均成功的 {mask.sum()} 个场景，按松手时刻对齐的中位数')
fig.savefig(out/'paths.png',dpi=170)
