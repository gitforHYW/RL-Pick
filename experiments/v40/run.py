"""V40. 用 V39 学生实际执行动作，先采集 Critic 数据，再做分组 PPO 比较。"""
from pathlib import Path
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
import torch
from student import Student, features
from rlpick.envs.forward_lift_env import ForwardLiftEnv

root = Path('logs/v40')
root.mkdir(exist_ok=True,parents=True)
device = 'cuda'
n = 1024
sigma = torch.tensor([.015]*6+[.03]*9,device=device)
keys = ('grasped','lifted','over_bin','released','success')


def load_actor():
    actor = Student().cuda()
    actor.load_state_dict(torch.load('logs/v39/agg_16000.pt',map_location='cpu',weights_only=True))
    return actor


@torch.no_grad()
def rollout(models, xy, noise, horizon=732):
    # 同步首回合。提前结束的副本只保留有效前缀，不能为同一事件重复计分。
    env.starts[2][0,:,:2] = origin+xy
    live = torch.ones_like(env.lifted)
    env.reset_done(live)
    obs = env.initial_obs.clone()
    events = live.new_zeros(n,len(keys))
    rows = []
    for t in range(horizon):
        x = features(obs,xy)
        z = ((x-models[0].center)/models[0].spread).clamp(-6,6)
        mu = torch.cat([m.actor[:-1](part) for m,part in zip(models,z.chunk(len(models)))])
        a = (mu+noise[t]).tanh()
        obs,_,term,timeout,f = env.step(a)
        hit = torch.stack([f[k] for k in keys],1) & live[:,None]
        first = hit & ~events
        events |= hit
        rows.append(torch.cat([z,mu,first,live[:,None]],1))
        live &= ~(term|timeout)
        if t in (349,731):
            print('step',t+1,events.view(len(models),-1,5).sum(1).tolist(),flush=True)
        if not live.any(): break
    return torch.stack(rows), events


def run():
    global env, origin
    torch.manual_seed(40001)
    base = load_actor()
    env = ForwardLiftEnv(n,max_steps=180,render=False,training=False,place=True,
                         device=torch.device(device),fixed_box_offset=(.0375,.020))
    env.reset()
    origin = env.starts[2][0,:,:2].clone()
    env.action_scale = base.scale.clone()
    xy = torch.rand(n,2,device=device)*.06-.03
    noise = torch.randn(732,n,15,device=device)*sigma
    data, ev = rollout([base],xy,noise)
    torch.save(data.cpu(),root/'warm.pt')
    print('WARM_READY',ev.sum(0).tolist(),flush=True)
    from optimize import experiment
    experiment(rollout,base,sigma,root,n)


if __name__ == '__main__':
    try: run()
    finally: app.close()
