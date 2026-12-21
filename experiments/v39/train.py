"""离线蒸馏。训练只使用成功轨迹，另用独立位置做闭环评测。"""
import sys
import torch
aggregate = "--aggregate" in sys.argv
from student import Student, features

torch.manual_seed(393)
torch.set_float32_matmul_precision('high')
path = 'logs/v39/'
data, events, scale = torch.load(path+'demos.pt', weights_only=True)
# 只将有效帧搬到训练池，避免超时填充或提前成功后的无效动作。
rows = data[(data[:,:,114] > 0) & events[None,:,4]].cuda()
if aggregate:
    extra, _, _ = torch.load(path+'dagger.pt',weights_only=True)
    # 只在短期教师尚能提供有意义标签的窗口聚合；排除已长时间错过抓取的轨迹。
    valid = (extra[:,:,114] > 0) & ((torch.arange(len(extra))[:,None]<265) | (extra[:,:,95]>.5))
    print('extra',int(valid.sum()))
    rows = torch.cat((rows,extra[valid].cuda()))
x = features(rows[:,:97], rows[:,97:99]*.03)
y = rows[:,99:114]
print('frames',len(x), 'successes',events[:,4].sum().item())
model = Student().cuda()
model.scale.copy_(scale)
model.center.copy_(x.mean(0))
model.spread.copy_(x.std(0).clamp_min(.12))
# 事件仅用于均衡抽样，学生前向传播无法访问它们。
groups = [torch.where(m)[0] for m in (rows[:,95]<.5, (rows[:,95]>.5)&(rows[:,96]<.5), rows[:,96]>.5)]
print('groups',list(map(len,groups)))
if aggregate:
    # 恢复原先输入归一化及参数，以较小学习率续训。
    model.load_state_dict(torch.load(path+'student_16000.pt',weights_only=True))
optimizer = torch.optim.AdamW(model.parameters(),lr=.00015 if aggregate else .001,weight_decay=.0001,fused=True)
steps = 16000
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000015)
# 前三维平移、三维旋转和九维手指分别计分，增加对平移误差的敏感度。
weight = x.new_tensor([2.]*3+[1.]*3+[.5]*9)
for step in range(1,steps+1):
    ids = torch.cat([g[torch.randint(len(g),(n,),device='cuda')] for g,n in zip(groups,[2304,1024,768])])
    err = model(x[ids])-y[ids]
    loss = (weight*err.square()).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    schedule.step()
    if step%2000==0:
        print(step, 'MAE',err.detach().abs().mean().item(),flush=True)
    if step in (4000, 8000, 16000):
        torch.save(model.state_dict(),path+('agg' if aggregate else 'student')+f'_{step}.pt')
