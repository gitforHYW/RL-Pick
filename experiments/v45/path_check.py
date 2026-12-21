"""从 home 测量真实搬运轨迹，保留夹持时刻和三维位置，单位为米。"""
import numpy as np
from reverse import *

@torch.no_grad()
def measure():
    n=256
    model,meter=setup(2*n)
    new=run.Student().cuda().eval()
    new.load_state_dict(torch.load(out/'flat_212.pt',map_location='cpu',weights_only=True))
    _,x,a=positions(451234,[n,0,0,0])
    pose(a.repeat(2))
    step=meter.tr.step
    path=[]
    def record(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity):
        placed=step(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity)
        # 水平偏移、方块底面距盒底高度、速度、是否夹持、是否在盒口上方有效携带。
        path.append(torch.cat([offset[:,:2],(offset[:,2]-extent[:,2]-floor)[:,None],velocity[:,:3],
                               contact[:,None],meter.frames[-1][:,:1],meter.tr.lifted[:,None]],1))
        return placed
    meter.tr.step=record
    d,ev=run.rollout([model,new],x.repeat(2,1),torch.zeros(400,2*n,15,device='cuda'),400)
    np.savez_compressed(out/'paths.npz',path=torch.stack(path).cpu().numpy(),ok=ev[:,4].cpu().numpy(),xy=x.cpu().numpy(),yaw=a.cpu().numpy())
    print('OK',ev[:,4].view(2,n).sum(1))
if __name__=='__main__':
    try: measure()
    finally: app.close()
