"""按初始偏移显示首回合结果，分别统计整个采样区域和实际落在外围的点。"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(font_path)
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

folder = Path('logs/v40/continuation')
data = np.loadtxt(folder/'position_test.csv',delimiter=',',skiprows=1)
assert data.shape == (4096,9)
assert np.allclose(data[:,2:4].reshape(4,-1,2)/np.array([3,5,8,12])[:,None,None],data[:1024,2:4]/3)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font_path).get_name(),'axes.unicode_minus':False,'font.size':11})
fig,axes = plt.subplots(2,2,figsize=(10,10))
colors = ['#c34a44','#e99b29','#7753b6','#008478']
labels = ['未稳定抓住','抓住但未抬升','抬升后未放好','成功放置']
for ax,limit in zip(axes.flat,[3,5,8,12]):
    rows = data[data[:,0]==limit*10]
    x,y = rows[:,2:4].T*100
    g,l,o,r,s = rows[:,4:].astype(int).T
    assert np.all(s<=l) and np.all(l<=g)
    print(limit,'counts',rows[:,4:].sum(0).astype(int),'place_if_lift',s.sum()/max(l.sum(),1))
    for level in reversed(range(4)):
        mask = (g+l+s)==level
        ax.scatter(x[mask],y[mask],color=colors[level],s=8,linewidths=0,alpha=.85)
    ax.add_patch(Rectangle((-3,-3),6,6,fill=False,linestyle='--',linewidth=1.4,color='#193854'))
    ax.set(xlim=(-limit*1.04,limit*1.04),ylim=(-limit*1.04,limit*1.04),aspect='equal',
           xticks=np.linspace(-limit,limit,5),yticks=np.linspace(-limit,limit,5))
    ax.set_title(f'±{limit} cm     放置成功率 {s.mean():.1%}',loc='left',color='#193854')
    ax.set_xlabel('X 偏移 (cm)')
    ax.set_ylabel('Y 偏移 (cm)')
    for side in ax.spines.values(): side.set_color('#ccd5df')
    ax.set_facecolor('#f4f7fa')
fig.suptitle('V40 第 26 轮   |   方块初始位置与抓放结果',fontsize=18,color='#193854',y=.985)
fig.legend([Line2D([],[],color=c,marker='o',linestyle='') for c in colors],labels,
           loc='upper center',bbox_to_anchor=(.5,.95),ncol=4,frameon=False)
fig.text(.5,.012,'虚线框为训练范围。每幅图各 1,024 个回合，坐标轴范围随测试范围变化。',ha='center')
fig.tight_layout(rect=(0,.035,1,.91))
fig.savefig(folder/'positions.png',dpi=170)
# 各档只使用自己新增的外圈，避免将大范围中恰好落在训练区内的成功也归给新区域。
for lo,hi in [(0,3),(3,5),(5,8),(8,12)]:
    d = np.max(np.abs(data[:,2:4]),axis=1)*100
    a = data[(data[:,0]==hi*10)&(d>lo)&(d<=hi)]
    print('band',lo,hi,len(a),a[:,4:].sum(0),a[:,-1].mean())
