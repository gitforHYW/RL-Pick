"""离线汇总独立评测数据，角度分组按正方形的 90° 周期折叠。"""
from pathlib import Path
import csv
import ast
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
root=Path('logs/v42')
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                     'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
lines=(root/'learn.log').read_text().splitlines()
fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for mode,label,color in [('flat','隐藏方块四元数','#3271ab'),('wave','连续周期编码','#c4681d')]:
    rows=[]
    for line in lines:
        if line.startswith('VALID ') and line.split()[2]==mode:
            rows.append([int(line.split()[1]),*ast.literal_eval(line[line.index('['):])])
    arr=np.asarray(rows)
    axes[0].plot(arr[:,0],arr[:,1],label=label,color=color,marker='o',ms=4)
axes[0].set(title='固定验证集 · 336 个非零偏航角',xlabel='追加 PPO 轮数',ylabel='稳定放置成功率 (%)')
axes[0].legend(frameon=False)
rows=[]
for file in sorted(root.glob('test_*.csv')):
    with file.open() as f:
        rows.extend(csv.DictReader(f))
if not rows: raise SystemExit
names=list(dict.fromkeys(r['model'] for r in rows))
groups=[[r for r in rows if r['model']==name] for name in names]
for group in groups:
    assert [[r[k] for k in ['x','y','yaw','test']] for r in group]==[[r[k] for k in ['x','y','yaw','test']] for r in groups[0]]
tasks=np.array([r['test'] for r in groups[0]])
a=np.array([float(r['yaw']) for r in groups[0]])
angles=(a+45)%90-45
keys=['grasped','lifted','over_bin','released','success']
ev=np.array([[[int(r[k]) for k in keys] for r in g] for g in groups])
with (root/'metrics.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['group','model','n',*keys,'pct','gain_vs_original','loss_vs_original'])
    for task in dict.fromkeys(tasks):
        keep=tasks==task
        for name,v in zip(names,ev):
            d=v[keep,-1]-ev[0,keep,-1]
            w.writerow([task,name,keep.sum(),*v[keep].sum(0),round(v[keep,-1].mean()*100,2),(d>0).sum(),(d<0).sum()])
bins=np.arange(-45,45,5)
for name,v,color in zip(names[1:],ev[1:],['#858585','#3271ab','#c4681d']):
    scores=[100*v[(tasks=='circle')&(angles>=i)&(angles<i+5),-1].mean() for i in bins]
    axes[1].plot(bins+2.5,scores,label=name,color=color,marker='o',ms=4)
axes[1].set(title='独立整圈测试 · 按等价偏航角分组',xlabel='等价偏航角 (°)',xticks=np.arange(-45,46,15))
axes[1].legend(frameon=False)
for ax in axes: ax.grid(axis='y',alpha=.25)
fig.savefig(root/'yaw.png',dpi=170)
