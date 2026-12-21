"""在 RLpick 根目录用系统 python3 运行。只读取日志，离线生成曲线和配对统计。"""
from pathlib import Path
import csv
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

root = Path(__file__).resolve().parents[2] / 'logs/v41'
font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
plt.rcParams.update({'axes.unicode_minus':False, 'axes.spines.top':False, 'axes.spines.right':False})
lines = (root/'long.log').read_text().splitlines()
fig, axes = plt.subplots(1, 3, figsize=(13,4),layout='constrained')
for branch, name, color in [('slow','保守更新','#2762ab'), ('fast','较大更新','#d36b18')]:
    # VALID 行的最后三个数字依次为完整成功数、内区成功数、外区成功数。
    rows = [list(map(int,re.findall(r'\d+',line))) for line in lines if line.startswith('VALID ') and branch in line]
    data = np.asarray(rows)
    for ax, title, total, counts in zip(axes,['全部','内区','外区'],[384,150,234],data[:,-3:].T):
        ax.plot(data[:,0],counts*100/total,'o-',color=color,label=name,markersize=4)
        ax.set(title=f'{title}  ·  每次 {total} 个位置', xlabel='从第 236 轮起的追加轮数')
        ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('完整放置成功率 (%)')
axes[0].legend(frameon=False)
fig.suptitle('固定验证集  |  方块 X、Y 各 ±8 cm，内区边界为 ±5 cm')
fig.savefig(root/'validation.png',dpi=165)
if not (root/'holdout.csv').exists():
    raise SystemExit

# 用样本编号匹配同一个位置，比较每种模型第一次尝试的结果。
rows = []
# 第二批使用独立的位置种子，样本编号在各批内重新从 0 开始。
for path in [root/'holdout.csv', root/'holdout_412218.csv']:
    if path.exists():
        with path.open() as f:
            rows.extend(csv.DictReader(f))
names = list(dict.fromkeys(r['checkpoint'] for r in rows))
groups = [[r for r in rows if r['checkpoint']==name] for name in names]
assert len(names)==3
for g in groups:
    assert [(r['id'],r['dx'],r['dy'],r['range_mm']) for r in g] == [(r['id'],r['dx'],r['dy'],r['range_mm']) for r in groups[0]]
xy = np.array([[float(r['dx']),float(r['dy'])] for r in groups[0]])*100
width = np.array([int(r['range_mm']) for r in groups[0]])
keys = ['grasped','lifted','over_bin','released','success']
ev = np.array([[[int(r[k]) for k in keys] for r in g] for g in groups])
outer = np.abs(xy).max(1)>5
regions = [('±3 cm',width==30),('±5 cm',width==50),('±8 cm',width==80),
           ('8 cm 内区',(width==80)&~outer),('8 cm 外区',(width==80)&outer),('±12 cm',width==120)]
with (root/'paired.csv').open('w') as f:
    w = csv.writer(f)
    w.writerow(['区域','模型','样本数',*keys,'成功率%','新增','丢失','变化pp','配对近似95%下界pp','上界pp'])
    for label,mask in regions:
        for name,events in zip(names,ev):
            diff = events[mask,-1]-ev[0,mask,-1]
            # 每个位置贡献 +1、0 或 -1。此区间只反映位置抽样，不反映重新训练的波动。
            delta = diff.mean()*100
            radius = 196*diff.std(ddof=1)/np.sqrt(mask.sum())
            w.writerow([label,name,mask.sum(),*events[mask].sum(0),round(events[mask,-1].mean()*100,2),
                        (diff>0).sum(),(diff<0).sum(),round(delta,2),round(delta-radius,2),round(delta+radius,2)])
fig,axes = plt.subplots(1,3,figsize=(13,4.8),layout='constrained')
for ax,name,events in zip(axes,names,ev):
    for ok,color,label in [(0,'#d06736','失败'),(1,'#087e78','成功')]:
        keep = (width==80)&(events[:,-1]==ok)
        ax.scatter(*xy[keep].T,s=9,c=color,alpha=.85,label=label,linewidths=0)
    ax.add_patch(plt.Rectangle((-5,-5),10,10,fill=False,linestyle='--',edgecolor='#313c55'))
    ax.set(aspect='equal',xlim=(-8,8),ylim=(-8,8),xlabel='X 偏移 (cm)',title=f'{name}   {events[width==80,-1].mean():.1%}')
axes[0].set_ylabel('Y 偏移 (cm)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',ncol=2,frameon=False)
fig.suptitle('独立测试  |  每个点代表同一位置的一次尝试')
fig.savefig(root/'positions.png',dpi=165)
