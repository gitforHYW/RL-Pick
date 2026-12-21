"""采集真实的未松手快照。保留关节速度、控制目标、方块姿态、接触计数。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v46'))
from ordered import *
from retreat import Retreat
from actor47 import Actor47
out=Path('logs/v47')
out.mkdir(exist_ok=True,parents=True)

def init(n):
    base,raw=setup(n)
    e=run.env
    e.transport.step=raw.original
    meter=Retreat(e)
    m=Actor47().cuda().eval()
    sd=m.load_state_dict(torch.load('logs/v46/actor_46.pt',map_location='cpu',weights_only=True),strict=False)
    assert sd.missing_keys==['extra'] and not sd.unexpected_keys
    m.requires_grad_(False)
    return m,e,meter

@torch.no_grad()
def collect():
    n=1024
    m,e,meter=init(n)
    w,x,a=positions(47001,[768,192,0,64])
    pose(a)
    e.starts[2][0,:,:2]=run.origin+x
    e.reset_done(torch.ones_like(e.lifted))
    obs=e.initial_obs.clone()
    bank={}
    for i in range(355):
        if i in (230,270,285,292,298,305):
            bank[i]=(capture(e,obs),tensors(meter))
            print('STEP',i,int(e.transport.released.sum()),int(e.grasped.sum()),flush=True)
        obs,*_=e.step(m(run.features(obs,x),meter.state()))
    print('END',int(meter.placed.sum()),int(meter.again.sum()),flush=True)
    torch.save((w,x,a,bank),out/'bank.pt')
if __name__=='__main__':
    try:collect()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:app.close()
