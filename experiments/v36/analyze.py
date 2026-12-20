import torch
v,r=torch.load('experiments/v36/probe.pt',weights_only=True)
lift=r[:,:,6].bool()
start=lift.float().argmax(0)
eligible=(r[:,:,8].bool() & lift)
p=r[start,torch.arange(len(v)),:3]
d=(r[:,:,:3]-torch.tensor([.31,.17,.127])).norm(dim=2)
best=d.masked_fill(~eligible,10).amin(0)
idx=best.argsort()[:10]
print('lift',lift.any(0).sum(),'over',r[:,:,9].amax(0).sum())
print('vel, pos, best, eligible')
for i in idx: print(i.item(), v[i].tanh().tolist(),p[i].tolist(),best[i].item(),eligible[:,i].sum().item())
for t in [0,5,20,40,60,100]:
 j=(start+t).clamp_max(len(r)-1)
 m=lift.any(0)&(v[:,1]>.8)&(v[:,0].abs()<.45)&(v[:,2].abs()<.2)
 a=r[j,torch.arange(len(v))]
 print(t,int(m.sum()),a[m,:10].mean(0))
print('mean action',r[start,torch.arange(len(v)),10:][lift.any(0)].mean(0))
