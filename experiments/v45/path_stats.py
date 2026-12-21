"""对照两个策略在相同初始场景且均成功的轨迹。只统计仍在夹持的搬运。"""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
p=Path('logs/v45')
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.unicode_minus':False})
d=np.load(p/'paths.npz')
n=len(d['xy'])
common=np.flatnonzero(d['ok'][:n]&d['ok'][n:])
print('paired',len(common))
fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
for g,(name,color) in enumerate([('V43','#b4552a'),('V45','#06766f')]):
    stats=[]; traces=[]
    for j in common:
        a=d['path'][:,j+n*g]
        xy=a[:,:2]*1000
        h=a[:,2]*1000
        dist=np.linalg.norm(xy,axis=1)
        end=np.flatnonzero(a[:,7])[-1]
        start=np.flatnonzero(a[:end+1,8])[0]
        peak=start+np.argmax(h[start:end+1])
        enter=np.flatnonzero(dist[start:end+1]<=60)+start
        k=enter[0] if len(enter) else end
        # 取松手前最后一次高于松手点 40 mm 的时刻。
        high=np.flatnonzero(h[peak:end+1]>=h[end]+40)+peak
        b=high[-1] if len(high) else peak
        stats.append([h[peak],dist[peak],h[end],dist[end],len(enter)>0,h[k],h[k]-h[end],
                      h[peak]-h[k],np.linalg.norm(xy[b]-xy[end]),dist[b],np.linalg.norm(a[b,3:5]),a[b,5],
                      h[k]>=72 and len(enter)>0,h[peak]-h[end]>=40,np.linalg.norm(xy[k]-xy[end])])
        traces.append(np.stack([dist[end-120:end+1],h[end-120:end+1],np.linalg.norm(a[end-120:end+1,3:5],axis=1)],1))
    s=np.array(stats)
    print(name,'median',np.round(np.median(s,0),3),'counts',s[:,[4,12,13]].sum(0))
    keep=s[:,4]>0
    print('enter',np.median(s[keep],0).round(2),'already down 40',sum(s[keep,7]>=40))
    valid=s[:,13]>0
    if valid.any(): print('last40',np.median(s[valid],0).round(3),'xy<=20',sum(s[valid,8]<=20),'xy<=30',sum(s[valid,8]<=30))
    curves=np.median(traces,0)
    ax[0].plot(curves[:,0],curves[:,1],color=color,lw=2.6,label=name)
    ax[0].scatter(*curves[-1,:2],s=60,color=color)
    ax[1].plot(np.arange(-120,1)/30,curves[:,2],color=color,lw=2.5,label=name)
ax[0].axhline(52,color='gray',ls='--',label='盒沿高度')
ax[0].axvline(60,color='gray',ls=':',label='距中心 60 mm')
ax[0].set(xlabel='离盒子中心的水平距离 (mm)，向右靠近',ylabel='方块底面相对盒底高度 (mm)',title='方块路径 · 圆点表示最后有效对捏')
ax[0].invert_xaxis()
ax[1].set(xlabel='相对最后有效对捏的时间 (s)',ylabel='方块水平速度 (m/s)',title='松手前的水平运动')
for a in ax:
    a.legend(frameon=False,fontsize=9)
    a.grid(alpha=.15)
fig.suptitle(f'相同初始位置和偏航角，两组均成功的 {len(common)} 次搬运 · 按松手时刻对齐的逐帧中位数')
fig.savefig(p/'path.png',dpi=160)
