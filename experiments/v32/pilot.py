"""从 home 配对短训，旧版与候选版每个种子共用初始化、方块偏移及探索噪声。"""
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
import torch,math,json,traceback
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.envs.opposition import LOCAL,pad_directions,directed_potential
from rlpick.envs.forward_reward import GAMMA
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.rollout_buffer import RolloutBuffer,Transition
from rlpick.ppo.update import PPOConfig,update_ppo

def run():
    n=128
    groups=[(seed,m) for seed in (17,83,211) for m in ('old','new')]
    torch.manual_seed(3202)
    e=ForwardLiftEnv(n*len(groups),device=torch.device('cuda:0'),max_steps=180,render=False,training=False,legacy_reward=31)
    e.reset()
    base=e.starts[2].clone()
    local=torch.nn.functional.normalize(e.tensor(LOCAL),dim=-1)
    def reset(seed):
        torch.cuda.manual_seed(seed)
        e.starts[2].copy_(base)
        e.starts[2][0,:,:2]+=torch.empty(n,2,device='cuda').uniform_(-.006,.006).repeat(len(groups),1)
        e.reset_done(torch.ones_like(e.lifted))
        return e.initial_obs.clone(),torch.zeros_like(e.scorer.zero)
    def step(a,prev):
        o,r,t,u,f=e.step(a)
        links=e.robot.get_link_transforms()[:,e.tip_ids]
        rel=e._finger_pads()-e._state()['cube'][:,None]
        directions=pad_directions(links[:,:,3:],local)
        p=directed_potential(f['gap'],rel,directions)
        new=r-f['rewards']['fingers']+GAMMA*p-prev
        return o,r,new,t,u,f,p
    models=[]
    for seed,_ in groups:
        torch.manual_seed(seed)
        net=ActorCritic(92,15).cuda()
        with torch.no_grad():
            torch.nn.init.orthogonal_(net.actor[-1].weight,gain=.01)
            net.actor[-1].bias.zero_()
            net.log_std[:6]=math.log(.22)
            net.log_std[6:]=math.log(.35)
        models.append((net,torch.optim.Adam(net.parameters(),lr=.0003),RolloutBuffer()))
    config=PPOConfig(minibatch_size=512,mean_penalty_coef=.01)
    obs,prev=reset(870)
    for it in range(62):
        for t in range(12):
            samples=[]
            for (seed,_),(net,_,_),o in zip(groups,models,obs.split(n)):
                torch.cuda.manual_seed(seed*10000+it*12+t)
                samples.append(net.sample_action(o))
            nxt,old,new,term,trunc,f,prev=step(torch.cat([v[0] for v in samples]),prev)
            with torch.no_grad():
                for i,(net,_,buf) in enumerate(models):
                    _,raw,lp,val=samples[i]
                    j=slice(i*n,(i+1)*n)
                    reward=old if groups[i][1]=='old' else new
                    buf.add(Transition(obs[j],raw,lp,val,reward[j],net.critic(nxt[j]).squeeze(1),term[j]|trunc[j],trunc[j]))
            obs=nxt
            if term.any():raise RuntimeError('unexpected early completion')
            if trunc.all():obs,prev=reset(871)
        for (seed,_),(net,opt,buf) in zip(groups,models):
            torch.cuda.manual_seed(500000+seed+it)
            update_ppo(net,opt,buf.make_batch(GAMMA,.95,torch.device('cuda')),config)
            buf.clear()
        if (it+1)%10==0:print('UPDATE',it+1,flush=True)
    with torch.no_grad():
        obs,prev=reset(872)
        rows=[]
        for t in range(372):
            a=torch.cat([net.actor(o).tanh() for (net,_,_),o in zip(models,obs.split(n))])
            obs,_,_,term,_,f,prev=step(a,prev)
            rows.append(torch.stack([f['gap'],f['pair'],f['contact_steps'],f['table_supported'],f['lifted'],prev,term],1))
        x=torch.stack(rows)
        torch.save(x.cpu(),'logs/orientation/pilot.pt')
        for group,b in zip(groups,x.split(n,1)):
            print('RESULT',group,'gap pair hold table lift potential',*[round(float(v),4) for v in [b[-1,:,0].mean(),b[-1,:,1].mean(),(b[:,:,2].amax(0)>=15).sum(),b[:,:,3].mean(),b[:,:,4].amax(0).sum(),b[:,:,5].amax(0).mean()]],flush=True)
try:run()
except Exception:traceback.print_exc();raise
finally:app.close()
