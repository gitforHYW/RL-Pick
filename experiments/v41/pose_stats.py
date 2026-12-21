"""以参考组第一次有效对捏的时刻为基准，逐 X 配对比较。"""
import torch
d,r,y,x=torch.load('logs/v41/pose_check.pt',weights_only=True)
valid=d[...,13].bool()
event=(d[...,14:17].bool()&valid[...,None]).any(0)
print('各组抬升次数，每行对应一个旋转，每列对应一个 Y')
print(event[...,2].sum(-1))
good=event[0,0,:,2]
print('参考抬升成功',good.sum())
# 参考组首次对捏，取同一时刻各组实际手掌中心和旋转差异。
t=d[:,0,0,:,14].argmax(0)
a=d[t[good],:,:,good].permute(1,2,0,3)
def median(z):
    return (z.median(-1).values*10).round()/10
def angle(q,b):
    return 2*torch.acos((q*b).sum(-1).abs().clamp(max=1)).rad2deg()
for j in [0,1]:
    print('组',j,'有效',a[j,:,:,13].sum(-1))
    print('掌心差mm',median((a[j,:,:,:3]-a[0,0,:,:3]).norm(dim=-1)*1000))
    print('各轴差mm',((a[j,:,:,:3]-a[0,0,:,:3]).median(1).values*1000).round())
    print('角度',median(angle(a[j,:,:,3:7],a[0,0,:,3:7])))
    print('余量',median(a[j,:,:,7:13].amin(-1)))
    print('靠限位', (a[j,:,:,7:13].amin(-1)<2).sum(-1))
    print('提前结束', (~valid[:,j]& (torch.arange(len(d))[:,None,None]<=t)).any(0).sum(-1))
    print('事件',event[j,:,good].sum(1))
print('首次接触步',t[good].median())
