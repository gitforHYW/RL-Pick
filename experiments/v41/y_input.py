"""初始 Y 特征的单通道干预实验，仅用于诊断。"""
import run
from probe import setup,torch,app,folder
from rlpick.envs.parallel_pick_place_env import rotate

def mul(a,b):
    # 四元数按 xyz,w 存储，乘法顺序对应世界轴左乘。
    x,s=a[:,:3],a[:,3:]
    y,t=b[:,:3],b[:,3:]
    return torch.cat((s*y+t*x+torch.cross(x,y,dim=1),s*t-(x*y).sum(1,True)),1)

@torch.no_grad()
def test():
    xs=torch.linspace(-75,75,31,device='cuda')
    ys=torch.tensor([-30,-55,-65,-75,-80],device='cuda').float()
    # 只改变最后一个输入通道，其余实时观测和真实物理位置保持原值。
    caps=torch.tensor([-80,-50,-45,-40,-30,-20,0],device='cuda')
    xy=torch.cartesian_prod(ys,xs).flip(1).repeat(len(caps),1)/1000
    seen=xy.clone()
    seen[:,1]=torch.maximum(seen[:,1],caps.repeat_interleave(len(xs)*len(ys))/1000)
    n=len(xy)
    actor=setup(n)
    actor.load_state_dict(torch.load(folder/'fast_120.pt',map_location='cpu',weights_only=True))
    e=run.env
    e.starts[2][0,:,:2]=run.origin+xy
    live=torch.ones_like(e.lifted)
    e.reset_done(live)
    obs=e.initial_obs.clone()
    center=e.reset_cube_pose[:,:3]-e.origins
    records=[]
    for t in range(360):
        a=actor(run.features(obs,seen))
        obs,_,term,timeout,f=e.step(a)
        records.append(torch.stack([live,f['pinch_contact'],f['grasped'],f['lifted'],f['success'],a[:,1]],1))
        live=live&~(term|timeout)
    d=torch.stack(records).view(360,len(caps),len(ys),len(xs),6).cpu()
    torch.save(d,folder/'y_input.pt')
    print('Y actions',d[:30,:,:,:,5].mean((0,3)))
    print('lift',((d[...,3]>0)&(d[...,0]>0)).any(0).sum(-1))
    print('place',((d[...,4]>0)&(d[...,0]>0)).any(0).sum(-1))
if __name__=='__main__':
    try: test()
    finally: app.close()
