import torch
d=torch.load('audit.pt',weights_only=True)
v=d['live']; ok=(d['ok']&v).any(0)
q=d['q'][:,:,None];a=-q[...,:3];r=d['rel'];b=2*torch.linalg.cross(a,r);p=r+q[...,3:]*b+torch.linalg.cross(a,b)
axis=p.abs().argmax(3);face=(axis+1)*p.gather(3,axis[...,None]).squeeze(-1).sign()
f=d['force'];hit=f.norm(dim=-1)>.05
both=hit&hit[:,:,1:2]&v[:,:,None];both[:,:,1]=False
adj=(both&(axis!=axis[:,:,1:2])).any(2)
opp=(both&(face==-face[:,:,1:2])).any(2)
ground=v&(d['h']<.003)
push=(ground*d['xy']).amax(0)>.015
keys=['reach','fingers','grip','lift','success','push','collision','fall','jerk','posture']
x=torch.stack([d[k] for k in keys],-1)
s=(x*(.997**torch.arange(len(v)))[:,None,None]*v[:,:,None]).sum(0)
# 旧标签在同一批重放上复核。新旧方块位置须吻合。
new=torch.load('../../v34_check/audit.pt',weights_only=True)
print('delta', (new['xy'].norm(dim=2)-d['xy'])[v].abs().max(), 'lift', new['lifted'].any(0).sum(), 'premature done', (new['lifted']&new['terminal']&v).sum())
m=push&~ok&(adj.sum(0)>opp.sum(0))&(adj.sum(0)>=5)
discount=.997**torch.arange(len(v))[:,None]*v
for sel in [ok,m]:
 print('group',sel.sum())
 for k in ['push','fingers']:
  print(k,*[float((z[k]*discount).sum(0)[sel].mean()) for z in (d,new)])
 a0=s.sum(1)
 a1=a0+((new['push']+new['fingers']-d['push']-d['fingers'])*discount).sum(0)
 print('total',a0[sel].mean(),a1[sel].mean(),'positive', (a1[sel]>0).sum())
