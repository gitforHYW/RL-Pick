"""用已知张手到位、悬停、错误姿态和离开等物理动作，对比课程的晋级判据。"""
from score import OUT,save
import torch,itertools
d=torch.load(OUT/'physics.pt',weights_only=True)
x=torch.load(OUT/'physics_steps.pt',weights_only=True)
# 成功样本应停在方块两侧，负例不能靠短暂路过、握拳或撑桌晋级。
names=['descend','idle','away','early','oscillate','hover','offset','press','swipe','squeeze','wrong_side','policy']
rows=[]
for s in ['mid','short']:
    for name in names:
        i=d['names'].index((s,name))
        rows.extend(range(i*9,i*9+9))
truth=torch.tensor([d['names'][i//9][1]=='descend' for i in rows])
fit=torch.tensor([i%9 in (1,3,4,5,7) for i in rows])
out=[]
for mm,pad,k in itertools.product((5,10,15,20,30),(12,15,20,25,40),(1,3,6,12,20,30)):
    aligned=(x['gap'][:,rows]<mm/1000)&(x['pair'][:,rows]<pad/1000)&(d['table'][:,rows]<5)&((d['cube'][:,rows,:2]-d['base'][rows,:2]).norm(dim=2)<.015)
    for mode,ok in [('peak',aligned.unfold(0,k,1).all(-1).any(0)),('last',aligned[-k:].all(0))]:
        result=dict(mm=mm,pad=pad,k=k,mode=mode)
        for kind,mask in [('fit',fit),('check',~fit)]:
            result[kind+'_fp']=int((ok&~truth&mask).sum())
            result[kind+'_fn']=int((~ok&truth&mask).sum())
        out.append(result)
save('gates.csv',out)
for key in ['peak','last']:
    r=[a for a in out if a['mode']==key]
    print(key,sorted(r,key=lambda a:a['fit_fp']+a['fit_fn'])[:2])
    print([a for a in r if (a['mm'],a['pad'],a['k']) in [(15,25,3),(10,20,6),(10,20,20),(10,20,30)]])

# 记录每条真实成功轨迹最早满足三个条件的时刻，在该分布上检查时间预算。
from rlpick.envs.forward_reward import ForwardCourse
s=torch.load(OUT/'stress.pt',weights_only=True)
r=torch.load(OUT/'stress_steps.pt',weights_only=True)
timings=[]
for start in ['short','mid']:
    chosen=torch.tensor([name==start for name,case in s['names']]).repeat_interleave(9)&(r['success']*r['valid']).any(0)
    for goal,field,length in [('approach','ready',6),('grasp','hold',15),('lift','success',1)]:
        y=r[field][:,chosen]>=length
        first=torch.where(y.any(0),y.float().argmax(0)+1,181)
        timings.append(dict(start=start,goal=goal,n=int(chosen.sum()),last=int(first.max()),
                            **{'step_'+str(t):int((first<=t).sum()) for t in (24,48,72,96,120,132,156,180)}))
save('timings.csv',timings)

# 在已知物理动作上比较按峰值和结束时抓取晋级。中途掉落与桌上捏住不抬分开判定。
levels=[]
for name in ['hold6','hold20','hold44','lose32','lose48','hold49','natural','manual']:
    sel=torch.tensor([case==name for start,case in s['names']]).repeat_interleave(9)
    valid=r['valid'][:,sel]
    grip=r['hold'][:,sel]>=15
    levels.append(dict(case=name,n=int(sel.sum()),ever=int((grip&valid).any(0).sum()),
                       end=int(grip[valid.sum(0)-1,torch.arange(sel.sum())].sum()),
                       lifted=int((r['success'][:,sel]*valid).any(0).sum())))
save('grip_gates.csv',levels)
