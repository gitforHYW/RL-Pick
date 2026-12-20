"""统计同一帧接触、相向接触、持续夹持和离桌。每行按独立回合计数。"""
import torch,csv,sys
from pathlib import Path
folder=Path(sys.argv[1] if len(sys.argv)>1 else 'logs/probe29')
groups,xy,x=torch.load(folder/'data.pt',weights_only=True)
rows=[]
for name in dict.fromkeys(groups):
    y=torch.cat([b for g,b in zip(groups,x.split(len(xy),1)) if g==name],1)
    c=y[:,:,:4]>.05
    hold=y[:,:,4]
    success=y[:,:,6].bool().any(0)
    def count(v):return int(v.any(0).sum())
    row=dict(group=name,n=y.shape[1],any=count(c.any(2)),single_only=int((c.sum(2).amax(0)==1).sum()),
        two=count(c.sum(2)>=2),thumb=count(c[:,:,1]),thumb_pair=count(c[:,:,1] & (c.sum(2)>=2)),
        opposed=count(hold>0),stable_before=count(hold[:30]>=15),stable=count(hold>=15),
        lift20=count(y[:,:,5]>=.02),success=int(success.sum()),table=count(y[:,:,7].bool()),
        highest_mm=round(float(y[:,:,5].max())*1000,2),palm_mm=round(float((y[94,:,9]-y[29,:,9]).mean())*1000,2))
    rows.append(row)
    print(*row.values())
    if success.any():
        z=y[0,success,10:]
        print(name,'mean',z.mean(0).numpy().round(3),'range',z.amin(0).numpy().round(2),z.amax(0).numpy().round(2))
with (folder/'results.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
