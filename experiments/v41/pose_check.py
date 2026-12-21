"""只用于诊断。复用同 X 的参考手指动作，在正常物理步进下平移或旋转抓取轨迹。"""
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
    # 第一组原策略，第二组只平移，随后各组绕方块中心改变手腕朝向。
    rotations=torch.tensor([[0,0,0]]*2+[[0,0,i] for i in [-15,-8,8,15]]+
                           [[i,0,0] for i in [-8,8]]+[[0,i,0] for i in [-8,8]],device='cuda').float()
    xy=torch.cartesian_prod(ys,xs).flip(1).repeat(len(rotations),1)/1000
    n=len(xy)
    actor=setup(n)
    actor.load_state_dict(torch.load(folder/'fast_120.pt',map_location='cpu',weights_only=True))
    e=run.env
    e.starts[2][0,:,:2]=run.origin+xy
    live=torch.ones_like(e.lifted)
    e.reset_done(live)
    obs=e.initial_obs.clone()
    center=e.reset_cube_pose[:,:3]-e.origins
    ref=torch.arange(n,device='cuda')%len(xs)
    angle=rotations.repeat_interleave(len(xs)*len(ys),0).deg2rad()
    sign=obs.new_tensor([-1,-1,-1,1])
    records=[]
    for t in range(360):
        a=actor(run.features(obs,xy))
        state=e._state()
        p=state["palm"]
        q=state["palm_quat"]
        # 前 80 步平滑引入偏移，之后跟踪参考手掌相对方块初始位置的运动。
        w=min(t/80,1)
        v=angle*w/2
        h=v.norm(dim=1,keepdim=True)
        r=torch.cat((v*torch.sinc(h/torch.pi),h.cos()),1)
        target=center[ref]+w*(center-center[ref])+rotate(r,p[ref]-center[ref])
        dq=mul(mul(r,q[ref]),q*sign)
        error=torch.cat((target-p,2*dq[:,:3]*dq[:,3:].sign()),1)
        cmd=a[ref].clone()
        cmd[:,:6]=(torch.cat([rotate(r,cmd[:,i:i+3]*actor.scale[i:i+3]) for i in [0,3]],1)+.18*error)/actor.scale
        cmd[:len(xs)*len(ys)]=a[:len(xs)*len(ys)]
        # 记录每个控制步的实际姿态、各关节离硬限位的角度和接触情况。
        lo,hi=e.limits[:,e.arm,:].unbind(-1)
        joints=state["q"][:,e.arm]
        margin=torch.minimum(joints-lo,hi-joints).rad2deg()
        rel=p-center
        obs,_,term,timeout,f=e.step(cmd.clamp(-1,1))
        flags=torch.stack([live,f['pinch_contact'],f['grasped'],f['lifted'],f['table_peak_n']],1)
        records.append(torch.cat((rel,q,margin,flags,error,obs[:,80:86]),1))
        live=live&~(term|timeout)
        if t%100==99: print(t, f['lifted'].sum().item(),flush=True)
    data=torch.stack(records).view(len(records),len(rotations),len(ys),len(xs),-1).cpu()
    torch.save((data,rotations.cpu(),ys.cpu(),xs.cpu()),folder/'pose_check.pt')

if __name__=='__main__':
    try: test()
    finally: app.close()
