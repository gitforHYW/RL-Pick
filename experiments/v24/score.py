"""按第一次终止截断，保存每个副本逐项折扣收益和每一步的审计数据。"""
import csv
from pathlib import Path
import torch
from rlpick.envs.forward_reward import Score, geometry, weighted, WEIGHTS, GAMMA

OUT = Path('logs/audit24')
OLD = ('approach','pinch','height','held_height','lift_bonus','table_collision','failure')


def score(d, source):
    base = d['base']
    # close 快照参考向量与环境完全相同。通过还原方块初始随机偏移获得标称位置。
    xy = torch.cartesian_prod(*[torch.tensor([-.001,0.,.001])]*2).repeat(len(d['names']),1)
    ref = d['ref'] - base
    ref[:,:2] += xy
    state = Score(len(base),'cpu',legacy=True)
    state.reset(slice(None),base,*geometry(d['init'],base,d['init_pads'],ref))
    frames = []
    for t,h in enumerate(d['h']):
        cube = d['cube'][t]
        gap,pair = geometry(d['palm'][t],cube,d['pads'][t],ref)
        f,passed,fail,contact,verified = state.step(gap,pair,cube,h,d['forces'][t],d['table'][t],d['act'][t])
        frames.append(dict(**weighted(f),gap=gap,pair=pair,hold=state.hold,ready=state.ready,
                           verified=verified,done=passed|fail,contact=contact))
    x = {k:torch.stack([f[k] for f in frames]) for k in frames[0]}
    # 此试验固定 180 步观察窗口。真实成功、掉落会截断，超时后的数据不计。
    done = x['done']
    assert torch.equal(done,(d['lift_bonus']>0)|(d['failure']<0))
    valid = (done.long().cumsum(0)-done.long())==0
    discount = valid * (GAMMA**torch.arange(len(done)))[:,None]
    raw = {**{'old_'+k:d[k] for k in OLD},**{'new_'+k:x[k] for k in WEIGHTS}}
    torch.save(dict(**raw,valid=valid,**x),OUT/(source+'_steps.pt'))
    totals = {k:(v*discount).sum(0) for k,v in raw.items()}
    for version in ['old','new']:
        combined = sum(v for k,v in raw.items() if k.startswith(version))
        totals[version]=(combined*discount).sum(0)
        totals[version+'_sum']=(combined*valid).sum(0)
    push = (d['cube'][:,:,:2]-base[:,:2]).norm(dim=2)
    def peak(v):
        return (v*valid).amax(0)
    totals.update(steps=valid.sum(0),passed=peak(x['success'])>0,ready=peak(x['ready']),hold=peak(x['hold']),
                  height_mm=peak(x['verified'])*1000,table_N=peak(d['table']),push_mm=peak(push*(d['h']<.003))*1000,
                  closest_mm=(x['gap'].masked_fill(~valid,10.)).amin(0)*1000,force_N=peak(d['forces'].norm(dim=-1).amax(2)),
                  end_mm=d['h'][valid.sum(0)-1,torch.arange(len(base))]*1000)
    rows=[]
    for i,(start,case) in enumerate(d['names']):
        for j in range(9):
            rows.append(dict(source=source,start=start,case=case,offset=j,split='check' if j in (0,2,6,8) else 'fit',
                             **{k:v[i*9+j].item() for k,v in totals.items()}))
    return rows


def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    rows=[]
    for src in ('physics','stress','split'):
        rows += score(torch.load(OUT/(src+'.pt'),weights_only=True),src)
    save('episodes.csv',rows)
    summary=[]
    for i in range(0,len(rows),9):
        group=rows[i:i+9]
        summary.append({k:(v if isinstance(v,str) else round(sum(x[k] for x in group)/9,5))
                        for k,v in group[0].items() if k not in ('split','offset')})
    save('cases.csv',summary)
    for m in summary:
        if m['start']=='mid' or m['passed'] or m['start']=='home':
            print(m['start'],m['case'],*[round(m[k],2) for k in ('old','new','ready','hold','height_mm','passed','end_mm')])
