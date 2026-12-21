"""独立位置复测，两批相同位置的三个模型逐一对比。"""
import csv,ast
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
root=Path("logs/v43")
font="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                     'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
rows=[]
for line in (root/'learn.log').read_text().splitlines():
    if line.startswith('VALID '):
        rows.append([int(line.split()[1]),*ast.literal_eval(line.split(' ',3)[3].split(' neg')[0])])
data=np.array(rows)
fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
for j,(width,n) in enumerate(zip([3,5,6,8],[96,128,96,320])):
    ax.plot(data[:,0],data[:,j+1]*100/n,'o-',ms=4,label=f'±{width} cm')
for t in [40,70,110]: ax.axvline(t,ls=':',color='grey',alpha=.6)
ax.legend(loc='lower right',ncol=2)
ax.set(title='固定验证集 · 竖直轴随机旋转 360°，虚线表示扩大训练范围',xlabel='追加训练轮数',ylabel='稳定放置成功率 (%)')
ax.grid(axis='y',alpha=.25)
fig.savefig(root/'curve.png',dpi=160)
rows=[]
for seed in [43801,43802]:
    with (root/f'test_{seed}.csv').open() as f:
        rows.extend(csv.DictReader(f))
names=list(dict.fromkeys(r['model'] for r in rows))
groups=[[r for r in rows if r['model']==name] for name in names]
for g in groups:
    assert len(g)==3072
    assert [(r['sample'],r['x'],r['y'],r['angle']) for r in g]==[(r['sample'],r['x'],r['y'],r['angle']) for r in groups[0]]
w=np.array([int(r['width']) for r in groups[0]])
x,y=np.array([[float(r['x']),float(r['y'])] for r in groups[0]]).T*100
keys=['grasped','lifted','over_bin','released','success']
ev=np.array([[[int(r[k]) for k in keys] for r in g] for g in groups])
regions=[(str(i),w==i) for i in [30,50,60,80]]+[('outer',(w==80)&(np.maximum(abs(x),abs(y))>5)),('negative',(w==80)&(y< -5)),('positive',(w==80)&(y>5))]
with (root/'result.csv').open('w') as f:
    write=csv.writer(f)
    write.writerow(['mm','model','n',*keys,'pct','gain','loss','delta_pp','95_halfwidth'])
    for name,mask in regions:
        for model,v in zip(names,ev):
            d=v[mask,-1]-ev[0,mask,-1]
            write.writerow([name,model,len(d),*v[mask].sum(0),round(100*v[mask,-1].mean(),2),(d>0).sum(),(d<0).sum(),round(100*d.mean(),2),round(196*d.std(ddof=1)/np.sqrt(len(d)),2)])
fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
for ax,v,name in zip(axes,ev,['原始 V42','只调整观测限幅','训练后 V43']):
    for ok,color,label in [(0,'#d56c38','失败'),(1,'#078279','成功')]:
        u=(w==80)&(v[:,-1]==ok)
        ax.scatter(x[u],y[u],s=8,c=color,linewidths=0,alpha=.85,label=label)
    ax.add_patch(plt.Rectangle((-5,-5),10,10,fill=False,ls='--',edgecolor='#26394d'))
    ax.set(aspect='equal',xlim=(-8,8),ylim=(-8,8),xlabel='X 偏移 (cm)',title=f'{name}   {v[w==80,-1].mean():.1%}')
axes[0].set_ylabel('Y 偏移 (cm)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',ncol=2,frameon=False)
fig.suptitle('全角度随机 · 每个点为同一初始位置和角度的一次尝试')
fig.savefig(root/'positions.png',dpi=165)
