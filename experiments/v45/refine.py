"""在最新策略采集的起点上再次进行短回合优化，逐步扩大起点分布，兼顾落地前和脱手速度。"""
from brake import *
@torch.no_grad()
def main():
    torch.manual_seed(45998)
    m,meter=setup(1024)
    it0=int(os.environ.get('START','49'))
    m.load_state_dict(torch.load(out/f'flat_{it0}.pt',weights_only=True,map_location='cpu'))
    m.requires_grad_(False)
    e=run.env
    _,x,a=positions(45998,[640,256,0,128])
    pose(a)
    e.starts[2][0,:,:2]=run.origin+x
    e.reset_done(torch.ones_like(e.lifted))
    obs=e.initial_obs.clone()
    bank={}
    hs=[]
    for step in range(360):
        if step in (0,195,230,260): bank[step]=capture(e,obs)
        f=run.features(obs,x)
        h=m.actor[:-2](((f-m.center)/m.spread).clamp(-6,6))
        hs.append(h)
        obs,_,_,_,_=e.step(m.actor[-2:](h))
    # 用同一策略自己的隐藏激活选方向。在不同位置都压低对前期抓取动作的影响。
    h=torch.stack(hs)
    time=torch.arange(len(h),device='cuda')[:,None]
    amps=torch.exp(-.5*((time-torch.tensor([270,282,292,302],device='cuda'))/6)**2)
    weight=torch.where(time<240,18.,1.)
    proj=torch.linalg.solve(h.flatten(0,1).T@(h*weight[:,:,None]).flatten(0,1)+torch.eye(128,device='cuda')*.1,
                            h.sum(1).T@(amps*weight))
    center=torch.zeros(4,15,device='cuda')
    for it in range(1,25):
        t=260 if it<=12 else 230 if it<=17 else 195 if it<=21 else 0
        scale=torch.tensor([.12,.16,.09]+[.025]*3+[.10]*9,device='cuda')*(.82**((it-1)//5))
        eps=torch.randn(32,4,15,device='cuda')
        w=center+torch.cat((eps,-eps))*scale
        w[0]=center
        ids=torch.randperm(len(x),device='cuda')%64
        v,z=rollout(m,meter,x,bank[t],t,w[ids],proj)
        frames=torch.stack(meter.frames)
        touch=(frames[:,:,1]<.005)&(frames[:,:,0].bool()|frames[:,:,5].bool())
        at=(touch.int().argmax(0)-1).clamp_min(0)
        impact=frames[at,torch.arange(len(x),device='cuda'),3]
        reward=utility(v,z)+v*(.22*torch.sigmoid((.25-impact)/.055)+.28*gentle(z))
        # 每一轮将所有候选放在同一批快照上比较，减去全批均值便于比较相对得分。
        reward-=reward.mean()
        r=torch.zeros(64,device='cuda').scatter_add_(0,ids,reward)/16
        best=r.topk(8).indices
        center=.15*center+.85*(w[best]*torch.softmax(r[best]*8,0)[:,None,None]).sum(0)
        print('ROUND',it,t,int(v.sum()),int((v&gentle(z)).sum()),flush=True)
        save(m,center,proj,it+200)
        if it in (6,12,17,21,24):
            v,z=rollout(m,meter,x,bank[0],0,center.expand(len(x),-1,-1),proj)
            log(f'VAL {it+200}',v,z)
if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
