"""V44 记录方块进入盒口后、最后一次有效对捏时的真实物理量。只对该实验实例挂接。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v43'))
from common43 import run,app,torch,init,positions,pose,inputs
from clip43 import clip
out=Path('logs/v44')
out.mkdir(exist_ok=True,parents=True)

class Meter:
    def __init__(self,env):
        self.tr=env.transport
        self.original=self.tr.step
        self.tr.step=self.step
        self.reset()

    def reset(self):
        self.frames=[]
        self.free=torch.zeros_like(self.tr.lifted)

    def step(self,rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity):
        placed=self.original(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity)
        # 首次四指完全脱离后不再更新高度，避免落地后再碰一下就被评为轻放。
        held=self.tr.in_delivery & contact & ~self.free
        self.free=self.free | self.tr.released
        height=offset[:,2]-extent[:,2]-floor
        self.frames.append(torch.stack((held,height,offset[:,:2].norm(dim=1),
                          velocity[:,:3].norm(dim=1),velocity[:,2],self.free),1))
        return placed

    def read(self,d):
        frames=torch.stack(self.frames)
        held=frames[:,:,0].bool() & d[:,:,-1].bool()
        times=torch.arange(len(d),device=d.device)[:,None]
        last=(held*times).amax(0)
        rows=torch.arange(len(last),device=d.device)
        high=frames[:,:,1].masked_fill(~held,-1).amax(0)
        # 厘米与秒只用于展示。所有记录均保留 SI 单位。
        h,xy,v,vz=frames[last,rows,1:5].T
        return torch.stack((h,xy,v,vz,high-h,last,held.any(0)),1)

def setup(n):
    m=init(n)
    m.load_state_dict(torch.load('logs/v43/flat_188.pt',map_location='cpu',weights_only=True))
    run.features=lambda o,x:clip(inputs(o,x,'flat'),m,'a3')
    return m,Meter(run.env)

def summary(tag,v,z):
    ok=v[:,4] & z[:,6].bool()
    a=z[ok]
    if len(a):
        print(tag,'success',int(ok.sum()),'quantiles',torch.quantile(a[:,:6],a.new_tensor([.1,.5,.9]),dim=0).cpu().numpy().round(4).tolist(),flush=True)

if __name__=='__main__':
    try:
        m,meter=setup(384)
        w,x,a=positions(44001,[384,0,0,0])
        pose(a)
        d,v=run.rollout([m],x,torch.zeros(400,384,15,device='cuda'),400)
        z=meter.read(d)
        summary('BASE',v,z)
        torch.save((v.cpu(),z.cpu()),out/'base.pt')
    finally: app.close()
