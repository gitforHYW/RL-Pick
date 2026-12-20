"""并行对照。三个配方、两个种子，各自独立的网络和 Adam，绝不读取历史模型。"""
import sys
FINAL = "--final" in sys.argv
if FINAL:
    sys.argv.remove("--final")
from isaacsim import SimulationApp
app=SimulationApp({'headless': True})
import torch, math, json, traceback
from rlpick.envs.pick_lift_env import PickLiftEnv
from rlpick.envs.forward_reward import Score, geometry, weighted, GAMMA
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.rollout_buffer import RolloutBuffer, Transition
from rlpick.ppo.update import PPOConfig, update_ppo

def main():
    n=128
    groups=[(s,m) for s in (17,83) for m in ('v23','full','approach')]
    if FINAL:
        groups=[(s,m) for s in (17,83) for m in ("joint","reach_only","mid_only","short_only")]
    count=n*len(groups)
    torch.manual_seed(121)
    e=PickLiftEnv(count,device=torch.device('cuda:0'),max_steps=180,render=False,training=False,fine=True)
    e.reset()
    # 每种配置看完全相同的位置扰动。三分之一短距离，三分之一中距离，其余自然起点。
    ids=e.ids.long()
    starts=e.tensor([2,1,0],torch.long)[(ids%n)%3]
    original=starts.clone()
    if FINAL:
        for i,(_,m) in enumerate(groups):
            if m in ("mid_only","short_only"):
                starts[i*n:(i+1)*n]=1 if m=="mid_only" else 2
    e.course.sample=lambda rows:starts[rows]
    xy=torch.empty(n,2,device='cuda').uniform_(-.006,.006).repeat(len(groups),1)
    e.starts[2][:,:,:2]+=xy
    state=Score(count,'cuda',legacy=True)
    def reset():
        e.reset_done(torch.ones_like(e.lifted))
        cube=e.reset_cube_pose[:,:3]-e.origins
        g,p=geometry(e.starts[4][starts,ids],cube,e.start_pads[starts,ids],e.reference)
        state.reset(slice(None),cube,g,p)
        return e.initial_obs.clone(),g
    loose=torch.zeros(count,device='cuda',dtype=torch.long)
    def step(action):
        o,r,t,u,f=e.step(action)
        s=e._state()
        gap,pair=geometry(s['palm'],s['cube'],e._finger_pads(),e.reference)
        feat,passed,fail,c,h=state.step(gap,pair,s['cube'],f['clearance'],s['force_vectors'],f['table_peak_n'],action)
        # 固定第一轮实验的候选配方，后续筛选最终系数不改变历史对照。
        loose.copy_(torch.where((gap<.015)&(pair<.025)&(f['table_peak_n']<5)&((s['cube'][:,:2]-state.base[:,:2]).norm(dim=1)<.015),loose+1,0))
        w=weighted(feat,dict(reach=2.,fingers=1.,grip=2.,lift=6.,success=8.,push=2.,collision=2.,fall=2.,jerk=0.))
        # 第三组前期只强化掌心接近和防撞，保留较小的指位引导。
        choices=dict(v23=r,full=sum(w.values()),approach=w['reach']+.25*w['fingers']+w['push']+w['collision']+w['fall'])
        if FINAL:
            exact=weighted(feat)
            whole=sum(exact.values())
            choices.update(joint=whole,mid_only=whole,short_only=whole,
                           reach_only=whole-exact["lift"]-exact["grip"]-exact["success"])
        reward=torch.cat([choices[m][i*n:(i+1)*n] for i,(_,m) in enumerate(groups)])
        return o,reward,t,u,gap,pair
    models=[]
    for seed,mode in groups:
        torch.manual_seed(seed)
        net=ActorCritic(80,15).cuda()
        with torch.no_grad():
            torch.nn.init.orthogonal_(net.actor[-1].weight,gain=.01)
            net.actor[-1].bias.zero_()
            net.log_std[:6]=math.log(.22)
            net.log_std[6:]=math.log(.25)
        models.append((net,torch.optim.Adam(net.parameters(),lr=.0003),RolloutBuffer()))
    # 同种子网络在每步使用相同的标准高斯样本。重置时不继承上一批的接触状态。
    config=PPOConfig(minibatch_size=512,mean_penalty_coef=.01)
    for it in range(16):
        if it%8==0:
            obs,_=reset()
        for t in range(12):
            samples=[]
            for (seed,_),(net,opt,buf),o in zip(groups,models,obs.split(n)):
                torch.cuda.manual_seed(seed*10000+it*12+t)
                samples.append(net.sample_action(o))
            nxt,reward,term,trunc,_,_=step(torch.cat([v[0] for v in samples]))
            if term.any().item():
                raise RuntimeError("实验中意外提前终止，请按副本复位再继续")
            with torch.no_grad():
                for i,(net,opt,buf) in enumerate(models):
                    a,raw,lp,val=samples[i]
                    j=slice(i*n,(i+1)*n)
                    buf.add(Transition(obs[j],raw,lp,val,reward[j],net.critic(nxt[j]).squeeze(1),term[j],trunc[j]))
            obs=nxt
        for (seed,_),(net,opt,buf) in zip(groups,models):
            torch.cuda.manual_seed(500000+seed+it)
            update_ppo(net,opt,buf.make_batch(GAMMA,.95,torch.device('cuda')),config)
            buf.clear()
        print("更新",it+1,flush=True)
    # 独立测试，不用探索噪声。改变方块位置并将各组放在相同的未见位置上。
    starts.copy_(original)
    torch.manual_seed(957)
    e.starts[2][:,:,:2]+=torch.empty(n,2,device='cuda').uniform_(-.006,.006).repeat(len(groups),1)-xy
    with torch.no_grad():
        obs,initial=reset()
        loose.zero_()
        rows=[]
        for t in range(120):
            act=torch.cat([net.actor(o).tanh() for (net,_,_),o in zip(models,obs.split(n))])
            obs,_,term,_,gap,pair=step(act)
            rows.append(torch.stack((gap,pair,state.ready if FINAL else loose,state.hold,e.table_peak,term,act[:,2]),1))
        x=torch.stack(rows)
        report=[]
        for i,(seed,mode) in enumerate(groups):
            for start in [2,1,0]:
                j=(starts==start)&(ids//n==i)
                y=x[:,j]
                best=y.amin(0); peak=y.amax(0)
                report.append(dict(seed=seed,mode=mode,start=e.STARTS[start],n=int(j.sum()),
                    initial_mm=float(initial[j].mean()*1000),min_mm=float(best[:,0].mean()*1000),
                    final_mm=float(y[-1,:,0].mean()*1000),pad_mm=float(best[:,1].mean()*1000),
                    last_ready=int((y[-1,:,2]>=6).sum()),last_hold=int((y[-1,:,3]>=15).sum()),ready=int((peak[:,2]>=3).sum()),grip=int((peak[:,3]>=15).sum()),
                    table=int((peak[:,4]>=5).sum()),z=float(y[:,:,6].mean())))
        print(json.dumps(report),flush=True)
        stem='logs/audit24/final' if FINAL else 'logs/audit24/pilot'
        torch.save(x.cpu(),stem+'.pt')
        with open(stem+'.json','w') as f:
            json.dump(report,f,indent=2)

try:
    main()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
