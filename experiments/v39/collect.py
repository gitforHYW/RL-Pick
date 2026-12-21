"""用 V38 原始回放路径收集动作标签。每列是一条轨迹，结束后的帧不进入训练。"""
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
import torch
from base import make_env
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Memory, Persistent
from rlpick.ppo.spatial import Spatial, OffsetActor

@torch.no_grad()
def run():
    torch.manual_seed(3981)
    n = 3584
    env, idx = make_env(torch.tensor([[.0375,.020]]).repeat(n,1))
    xy = torch.rand(n,2,device='cuda') * .06 - .03
    env.starts[2][0,:,:2] += xy
    env.reset_done(torch.ones_like(env.lifted))
    obs = env.initial_obs.clone()
    ck = torch.load('logs/ppo_v38/run_bsva1dj_/model_10.pt',map_location='cpu',weights_only=True)
    net, pol, layer = ActorCritic(97,15), Persistent(), Spatial()
    for m,k in zip((net,pol,layer),('model_state_dict','persistent','spatial')):
        m.load_state_dict(ck[k])
        m.cuda().eval().requires_grad_(False)
    memory = Memory(env)
    bias,draw = layer.commands(layer.features(env),pol.sample(n,False)*pol.scale)
    actor = OffsetActor(net,bias)
    # 学生固定采用各轴的最大步长，保持教师指令对应的实际位移不变。
    scale = torch.maximum(memory.base,memory.mobile)
    print('SCALE',memory.base,scale,flush=True)
    live = torch.ones_like(env.lifted)
    data = []
    events = live.new_zeros(n,5)
    prev = obs.new_zeros(n,15)
    for step in range(732):
        a = memory.action(env,actor,obs,draw)
        label = a.clone()
        label[:,:6] *= env.action_scale / scale
        # 保存转换后的上一动作，避免训练时泄露教师动作尺度。
        x = obs.clone()
        x[:,59:74] = prev
        data.append(torch.cat((x,xy/.03,label,live[:,None]),1))
        prev = label
        obs,_,t,u,f = env.step(a)
        events |= live[:,None] & torch.stack([f[k] for k in ('grasped','lifted','over_bin','released','success')],1)
        live &= ~(t|u)
        if step%100 == 99:
            print(step,events.sum(0).tolist(),flush=True)
        if not live.any(): break
    torch.save((torch.stack(data).cpu(),events.cpu(),scale.cpu()),'logs/v39/demos.pt')
    print('DONE',len(data),events.sum(0).tolist(),flush=True)

try: run()
finally: app.close()
