"""冻结已学的动作方向，只搜索两个控制减速的输出权重。"""
from refine import *

@torch.no_grad()
def fit():
    m,e,meter=init(1024)
    _,x,_,bank=torch.load(out/'bank.pt',weights_only=True,map_location='cuda')
    sd=torch.load(out/'actor_b30.pt',weights_only=True,map_location='cuda')
    m.extra=sd['extra']
    m.load_state_dict(sd)
    # 每组共享相同快照，按末段手掌移动距离和最终撤离高度筛选。
    best=-1.
    for b,k in [(-12,16),(-10,12),(-14,14),(-9,9),(-16,20)]:
        w=torch.cat([sd['extra'],torch.zeros_like(sd['extra'][:1])])
        w[-1,:2]=w.new_tensor([b,k])
        obs=restore(e,bank[285][0])
        for key,v in bank[285][1].items():getattr(meter,key).copy_(v)
        for t in range(285,378):
            obs,*_=e.step(m.policy(run.features(obs,x),meter.state(),w))
            if t==361:before=meter.delta.clone()
        r=meter.record()
        motion=(meter.delta-before).norm(dim=1)
        value=float((score(r)+.6*torch.exp(-motion/.005)*r[:,1]).mean())
        log(f'GATE {b} {k} {value:.4f} motion_mm {float(motion[r[:,1]>0].median())*1000:.3f}',r)
        if value>best:
            best=value
            m.extra=w
            torch.save(m.state_dict(),out/'actor_final.pt')
if __name__=='__main__':
    try:fit()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:app.close()
