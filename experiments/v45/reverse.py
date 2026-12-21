"""V45 反向课程。快照仅提供真实起点，不回放未来动作。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v44'))
from measure import setup,run,torch,positions,pose,app
from reward import gentle,terminal_score
out=Path('logs/v45')
out.mkdir(exist_ok=True,parents=True)
# 必须保留控制器内部目标、计数和接触历史，单独恢复关节位置会使夹持松开。
attrs='steps targets arm_goal contact_steps air_steps support_steps last_action lifted grasped phase best_clearance previous_enclosure best_pad_distance table_peak'.split()

def tensors(obj):
    return {k:v.clone() for k,v in vars(obj).items() if isinstance(v,torch.Tensor)}

def capture(e,obs):
    return dict(obs=obs.clone(),j=e.robot.get_dof_positions().clone(),
                dq=e.robot.get_dof_velocities().clone(),cube=e.cube.get_transforms().clone(),
                vel=e.cube.get_velocities().clone(),scorer=tensors(e.scorer),transport=tensors(e.transport),
                controller={k:getattr(e,k).clone() for k in attrs if hasattr(e,k)})

def restore(e,s):
    # 同一批并行环境按原 PhysX 行序写回，保留每个机器人和物体的世界原点。
    e.robot.set_dof_positions(s['j'],e.ids)
    e.robot.set_dof_velocities(s['dq'],e.ids)
    e.cube.set_transforms(s['cube'],e.ids)
    e.cube.set_velocities(s['vel'],e.ids)
    for obj,fields in [(e,s['controller']),(e.scorer,s['scorer']),(e.transport,s['transport'])]:
        for k,v in fields.items(): getattr(obj,k).copy_(v)
    e._set_targets(e.ids)
    return s['obs'].clone()

@torch.no_grad()
def collect():
    n=1024
    m,meter=setup(n)
    e=run.env
    _,x,a=positions(45009,[n,0,0,0])
    pose(a)
    e.starts[2][0,:,:2]=run.origin+x
    e.reset_done(torch.ones_like(e.lifted))
    obs=e.initial_obs.clone()
    snapshots={}
    hs=[]
    for t in range(360):
        if t in (0,195,230,255,265):
            snapshots[t]=capture(e,obs)
        f=run.features(obs,x)
        h=m.actor[:-2](((f-m.center)/m.spread).clamp(-6,6))
        hs.append(h.half())
        obs,_,_,_,info=e.step(m.actor[-2:](h))
    ok=e.transport.settled>=8
    original=torch.stack([v[:,5] for v in meter.frames]).any(0)
    print('BASE',int(ok.sum()),int(original.sum()),flush=True)
    torch.save((x,a,snapshots,torch.stack(hs),ok),out/'bank.pt')
    for t in (265,255,230,195):
        obs=restore(e,snapshots[t])
        meter.reset()
        held=e.grasped.clone()
        success=torch.zeros_like(held)
        for step in range(360-t):
            obs,_,_,_,info=e.step(m(run.features(obs,x)))
            success|=info['success']
            if step==4: print('HOLD',t,int(held.sum()),int((held&info['pinch_contact']).sum()),flush=True)
        print('RESTORE',t,int(success.sum()),int((success&ok).sum()),flush=True)

if __name__=='__main__':
    try: collect()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
