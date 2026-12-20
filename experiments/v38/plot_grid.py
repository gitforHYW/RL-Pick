"""把 grid.py 的逐回合记录整理成带数值的 XY 热力图及可复查的 CSV。"""
from pathlib import Path
import csv,sys
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
import numpy as np
out=Path("logs/ppo_v38/grid_balanced" if "--balanced" in sys.argv else "logs/ppo_v38/grid")
xy,box,e,peak,travel=torch.load(out/'results.pt',weights_only=True)
assert (len(e),len(torch.unique(xy,dim=0)))==(3380,169)
assert torch.equal(e[:,0],peak>=15)
assert not (e[:,1:5]&~e[:,:4]).any()
counts=e.view(13,13,20,7).sum(2)
with (out/'episodes.csv').open('w',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['方块X偏移mm','方块Y偏移mm','盒子X偏移mm','盒子Y偏移mm','夹持','抬升','到盒口','松手','放稳','有对捏','有桌面支撑','抬升前最长对捏步数','抬升前最大水平位移mm'])
    for p,b,flags,t,d in zip(xy,box,e,peak,travel):
        w.writerow([*p.tolist(),*(b*1000).tolist(),*flags.int().tolist(),int(t),float(d)*1000])
with (out/'positions.csv').open('w',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['方块X偏移mm','方块Y偏移mm','回合数','夹持率%','抬升率%','到盒口率%','松手率%','放稳率%'])
    for p,c in zip(xy[::20],counts.reshape(-1,7)):
        w.writerow([*p.tolist(),20,*(c[:5]*5).tolist()])
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
colors=LinearSegmentedColormap.from_list('rates',['#922f40','#e5815d','#fff4c5','#64c2ac','#075763'])
fig,axes=plt.subplots(1,2,figsize=(16,9.5))
fig.subplots_adjust(left=.068,right=.977,bottom=.17,top=.85,wspace=.15)
fig.text(.068,.938,'V38   /   方块起始位置与抓取成功率',fontproperties=font,fontsize=22,color='#122c40')
fig.text(.068,.903,'每格 20 次，数字为成功率（%）     ·     方块中心基准 (360, −160) mm     ·     每格使用同一组 20 个盒子偏移（各轴 ±50 mm）',fontproperties=font,fontsize=12,color='#42596c')
for ax,j,name in zip(axes,[0,1],['稳定夹持','成功抬升']):
    a=counts[:,:,j].T.numpy()*5
    im=ax.imshow(a,origin='lower',cmap=colors,vmin=0,vmax=100)
    ax.set_title(f'{name}     {a.mean():.1f}%',fontproperties=font,fontsize=17,loc='left',pad=10,color='#173445')
    for y,x in np.ndindex(a.shape):
        v=a[y,x]
        ax.text(x,y,str(v),ha='center',va='center',fontsize=10,color='white' if v>=85 or v<=10 else '#172c36')
    ticks=list(range(-30,31,5))
    ax.set_xticks(range(13),ticks)
    ax.set_yticks(range(13),ticks)
    ax.set_xlabel('X 偏移 (mm)',fontproperties=font,fontsize=12)
    ax.set_ylabel('Y 偏移 (mm)',fontproperties=font,fontsize=12)
    ax.tick_params(length=0,pad=6)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.set_xticks(np.arange(.5,12.5),minor=True)
    ax.set_yticks(np.arange(.5,12.5),minor=True)
    ax.tick_params(which='minor',length=0)
    ax.grid(which='minor',lw=.65,color='white',alpha=.55)
bar=fig.colorbar(im,cax=fig.add_axes([.31,.066,.4,.018]),orientation='horizontal',ticks=[0,25,50,75,100])
bar.outline.set_visible(False)
fig.text(.5,.009,'从标准姿态开始，关闭探索噪声。抬升要求连续对捏至少 15 步，方块最低点连续 6 步离桌至少 10 cm。',ha='center',fontproperties=font,fontsize=11,color='#42596c')
fig.savefig(out/'heatmap.png',dpi=160)
fig.savefig(out/'heatmap.pdf')
fig.savefig(out/'preview.png',dpi=70)
print('totals',e.sum(0))
print('y',counts[:,:,1].sum(0),'x',counts[:,:,1].sum(1))
print('lift',counts[:,:,1].T)
print('failed',[(int(mask.sum()),int((mask&e[:,6]).sum()),int((mask&(travel>.025)).sum())) for mask in [~e[:,5],e[:,5]&~e[:,0],e[:,0]&~e[:,1]]])
