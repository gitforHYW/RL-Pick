import torch
import sys
from rlpick.envs.opposition import LOCAL,pad_directions,opposition
from rlpick.envs.forward_reward import enclosure
d=torch.load(sys.argv[1] if len(sys.argv)>1 else "logs/orientation/physics.pt",weights_only=True)
ok=d['ok'].any(0)
test=torch.arange(len(ok))%2==1
if len(sys.argv)>1: test=torch.ones_like(test)
print("test",test.sum(),ok[test].sum())
local=torch.nn.functional.normalize(torch.tensor(LOCAL),dim=-1)
for t in (4,14,29):
    g=d['gap'][t]
    rel=d['rel'][t]
    n=pad_directions(d['q'][t],local)
    old=enclosure(g,rel,torch.zeros_like(rel[:,0]),torch.zeros_like(g))[0]
    new,pos,face=opposition(rel,n)
    rev=opposition(rel,-n)[0]
    for mask in (test,test & (d['h'][29]>=15)):
        def auc(v):
            a=v[mask&ok][:,None]-v[mask&~ok][None,:]
            return round(float(((a>0).float()+.5*(a==0)).mean()),3)
        print(t+1,int(mask.sum()),*[auc(v) for v in (old,pos,face,new,rev)],'mean',*[round(float(v[mask&ok].mean()),3) for v in (new,rev)],'fails',round(float(new[mask&~ok].mean()),3))

# 检查实际门控差分的前 30 步折扣回报，不能把裸几何分的 AUC 当成训练收益。
from rlpick.envs.opposition import directed_potential
a,b=[],[]
for t in range(30):
    rel=d['rel'][t]
    g=d['gap'][t]
    h=d['h'][t]
    a.append(enclosure(g,rel,torch.zeros_like(rel[:,0]),h)[0])
    b.append(directed_potential(g,rel,pad_directions(d['q'][t],local)))
mask=test
for values in (a,b):
    p=torch.stack(values)
    reward=.997*p-torch.cat([p[:1]*0,p[:-1]])
    print('AUC at peak and final of gated potential',auc(p.amax(0)),auc(p[-1]),'discounted sum',auc((reward*.997**torch.arange(30)[:,None]).sum(0)))
