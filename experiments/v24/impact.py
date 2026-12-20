"""不参与选参的外力反例。机器人零动作，方块由外部初速度扰动。"""
from score import OUT, score, save, torch
d=torch.load(OUT/'impact.pt',weights_only=True)
rows=score(d,'impact')
for i,r in enumerate(rows):
    r['split']='external'
    r['raw_max_mm']=float(d['h'][:,i].max()*1000)
save('external.csv',rows)
for i,label in enumerate(d['names']):
    part=rows[9*i:9*i+9]
    print(label,'离桌峰值',round(max(r['raw_max_mm'] for r in part),2),'失败数',sum(r['new_fall']<0 for r in part),
          '新抬升分',max(r['new_lift'] for r in part),'总分均值',round(sum(r['new'] for r in part)/9,2))
