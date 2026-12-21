"""方块平放，真实旋转碰撞体。不同输入编码只作用于网络看到的四元数。"""
from pathlib import Path
import run
from probe import setup, torch, app, Student
from student import features as raw
folder=Path("logs/v42")
base=Path("logs/v41/fast_120.pt")

def start(n):
    actor=setup(n)
    actor.load_state_dict(torch.load(base,map_location='cpu',weights_only=True))
    print('QUAT',actor.center[51:55],actor.spread[51:55],flush=True)
    return actor

def pose(yaw):
    half=yaw.deg2rad()/2
    q=run.env.starts[3][0]
    q[:,:2]=0
    q[:,2]=half.sin()
    q[:,3]=half.cos()

def encode(obs,xy,mode):
    x=raw(obs,xy)
    if mode=='raw': return x
    # q 按 wxyz 排列。右乘局部 Z 轴的 90 度整数倍，保留倾斜，选择最靠近单位旋转的等价表示。
    w,i,j,k=x[:,51:55].unbind(1)
    h=torch.round(torch.atan2(k,w)/(torch.pi/4))*(torch.pi/4)
    c,s=h.cos(),h.sin()
    canon=torch.stack([w*c+k*s,i*c-j*s,j*c+i*s,k*c-w*s],1)
    if mode=='flat': canon[:]=canon.new_tensor([1,0,0,0])
    if mode=='weak': canon[:,3]*=.10
    x[:,51:55]=canon
    return x

def main():
    modes=['raw','canon','weak','flat']
    angles=torch.tensor([0,-5,5,-10,10,-15,15,-20,20,-25,25,-30,30,-35,35,-40,40,45,90,135,180],device='cuda')
    k=40
    n=len(modes)*len(angles)*k
    m=start(n)
    torch.manual_seed(42001)
    xy=(torch.rand(k,2,device='cuda')*.06-.03).repeat(len(modes)*len(angles),1)
    pose(angles.repeat_interleave(k).repeat(len(modes)))
    run.features=lambda obs,xy:torch.cat([encode(o,p,mode) for o,p,mode in zip(obs.chunk(4),xy.chunk(4),modes)])
    _,ev=run.rollout([m],xy,torch.zeros(400,n,15,device='cuda'),400)
    stats=ev.reshape(4,-1,k,5).cpu()
    torch.save((angles.cpu(),xy.cpu(),stats),folder/'baseline.pt')
    print('ANGLES',angles.tolist())
    for mode,r in zip(modes,stats):
        print(mode,'lift',r[:,:,1].sum(1).tolist(),'place',r[:,:,4].sum(1).tolist(),flush=True)

if __name__=='__main__':
    try: main()
    finally: app.close()
