"""用候选策略重新采集快照，以 PPO 进行反向课程微调，最后从标准复位训练。"""
from reverse import *
from long import update,restore as restore_critic
from optimize import fit,targets
import os

@torch.no_grad()
def sample(e,m,meter,x,a,t,snapshot,noise):
    # 正常复位和快照复位最终走同一套策略、同一个物理步进函数。
    alive=torch.ones_like(e.lifted)
    if t:
        obs=restore(e,snapshot)
    else:
        pose(a)
        e.starts[2][0,:,:2]=run.origin+x
        e.reset_done(alive)
        obs=e.initial_obs.clone()
    meter.reset()
    events=alive.new_zeros(len(x),5)
    rows=[]
    for i in range(len(noise)):
        f=run.features(obs,x)
        z=((f-m.center)/m.spread).clamp(-6,6)
        mu=m.actor[:-1](z)
        obs,_,term,timeout,info=e.step((mu+noise[i]).tanh())
        hits=torch.stack([info[k] for k in run.keys],1)&alive[:,None]
        rows.append(torch.cat([z,mu,hits&~events,alive[:,None]],1))
        events|=hits
        alive=alive&~(term|timeout)
    d=torch.stack(rows)
    return d,events,meter.read(d)

@torch.no_grad()
def bank_for(e,m,x,a):
    pose(a)
    e.starts[2][0,:,:2]=run.origin+x
    e.reset_done(torch.ones_like(e.lifted))
    obs=e.initial_obs.clone()
    bank={}
    for step in range(256):
        if step in (195,230,255): bank[step]=capture(e,obs)
        obs,_,_,_,_=e.step(m(run.features(obs,x)))
    return bank

def main():
    torch.manual_seed(45510)
    n=512
    m,meter=setup(n)
    m.load_state_dict(torch.load(out/('flat_'+os.getenv('START','49')+'.pt'),weights_only=True,map_location='cpu'))
    e=run.env
    critic,vo,_=restore_critic()
    state=torch.load('logs/v43/training_188.pt',weights_only=True,map_location='cpu')
    critic.load_state_dict(state['critic'])
    vo.load_state_dict(state['value_opt'])
    opt=torch.optim.Adam(m.parameters(),fused=True)
    opt.load_state_dict(state['opt'])
    opt.param_groups[0]['lr']=3e-6
    _,x,a=positions(45510,[416,96,0,0])
    bank=bank_for(e,m,x,a)
    _,vx,va=positions(45511,[512,0,0,0])
    for it in range(41):
        if it:
            t=255 if it<=16 else 230 if it<=26 else 195 if it<=34 else 0
            nx,na=(x,a) if t else positions(45600+it,[384,96,0,32])[1:]
            noise=torch.randn(368-t,n,15,device='cuda')*run.sigma
            d,v,z=sample(e,m,meter,nx,na,t,bank.get(t),noise)
            # 拉开轻放与滑入之间的回报差，同时惩罚触底前速度过大。
            frames=torch.stack(meter.frames)
            close=(frames[:,:,1]<.005)&(d[:,:,108].cumsum(0)>0)&d[:,:,-1].bool()
            at=(close.int().argmax(0)-1).clamp_min(0)
            speed=frames[at,torch.arange(n,device='cuda'),3]
            smooth=torch.sigmoid((.23-z[:,2])/.045)
            reward=.42*terminal_score(z)+.22*smooth+.22*gentle(z)+.14*torch.sigmoid((.32-speed)/.06)
            d[:,:,110]*=reward
            if it==1:
                good=d[:,:,-1].bool()
                fit(critic,vo,d[:,:,:91][good],targets(d)[1][good],400)
            count,kl=update(m,critic,opt,vo,d,noise,.014,.18)
            print('TRAIN',it,t,int(v[:,4].sum()),int((v[:,4]&gentle(z)).sum()),count,kl,opt.param_groups[0]['lr'],flush=True)
        if it in (0,8,16,26,34,40):
            d,v,z=sample(e,m,meter,vx,va,0,None,torch.zeros(390,n,15,device='cuda'))
            ok=v[:,4]
            print('VALID',it,int(ok.sum()),int((ok&gentle(z)).sum()),z[ok,:5].median(0).values.tolist(),flush=True)
            torch.save(m.state_dict(),out/f'flat_{100+it}.pt')
            torch.save(dict(critic=critic.state_dict(),opt=opt.state_dict(),value_opt=vo.state_dict(),iteration=it),out/f'training_{100+it}.pt')
if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
