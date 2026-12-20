"""按盒子 Y 分层统计，避免把不同测试位置的影响混在一起。"""
from pathlib import Path
import csv,torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
out=Path("logs/ppo_v38/grid_balanced")
xy,b,e,peak,travel=torch.load(out/'results.pt',weights_only=True)
c=e.reshape(13,13,4,5,7).float()
box=c.mean((0,1))
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
fig,ax=plt.subplots(figsize=(7.5,7))
fig.subplots_adjust(left=.15,right=.94,bottom=.16,top=.8)
fig.text(.10,.92,'盒子放在哪里，方块更容易被抬起？',fontproperties=font,fontsize=18)
fig.text(.10,.855,'每格覆盖 169 个方块位置，数字为成功抬升率。',fontproperties=font,fontsize=12)
ax.imshow(box[:,:,1].T,origin='lower',cmap='RdYlGn',vmin=0,vmax=1,aspect='auto')
for i in range(4):
    for j in range(5):
        v=box[i,j,1].item()
        ax.text(i,j,f'{v:.1%}',fontsize=14,ha='center',va='center',color='white' if v>.8 or v<.15 else 'black')
ax.set_xticks(range(4),[-37.5,-12.5,12.5,37.5])
ax.set_yticks(range(5),[-40,-20,0,20,40])
ax.set_xlabel('盒子 X 偏移 (mm)',fontproperties=font,fontsize=12)
ax.set_ylabel('盒子 Y 偏移 (mm)',fontproperties=font,fontsize=12)
fig.savefig(out/'box.png',dpi=160)
with (out/'boxes.csv').open('w',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['盒子X偏移mm','盒子Y偏移mm','回合数','夹持率%','抬升率%','到盒口率%','松手率%','放稳率%'])
    for pos,row in zip(b[:20],box.reshape(20,7)):
        w.writerow([*(pos*1000).tolist(),169,*(row[:5]*100).tolist()])
print('BOX XY',box[:,:,1])
print('BOX Y',c.mean((0,1,2))[:,:5])
print('CUBE Y',c.mean((0,2,3))[:,1])
print('CUBE X',c.mean((1,2,3))[:,1])
print('cross',c.mean((0,2))[:,:,1])
