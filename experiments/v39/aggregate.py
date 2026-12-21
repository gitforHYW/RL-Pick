"""用 V38 原始回放路径收集动作标签。每列是一条轨迹，结束后的帧不进入训练。"""
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
import torch
from student import Student, features
from base import make_env
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Memory, Persistent
from rlpick.ppo.spatial import Spatial, OffsetActor

@torch.no_grad()
def run():
    torch.manual_seed(3982)
    n = 2048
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
    student = Student().cuda().eval()
    student.load_state_dict(torch.load('logs/v39/student_16000.pt',weights_only=True))
    # 每条轨迹固定一个学生接管比例，包含完全由学生控制的副本。
    prob = torch.linspace(.5,1.,n,device='cuda')[:,None]
    prob[n//2:] = 1.
    ratio = torch.ones_like(obs[:,:6])
    data = []
    events = live.new_zeros(n,5)
    prev = obs.new_zeros(n,15)
    for step in range(380):
        # 教师查看相同物理状态。上一动作需恢复为教师对应时刻的归一化尺度。
        teacher_obs = obs.clone()
        teacher_obs[:,59:65] = (obs[:,59:65]/ratio).clamp(-1,1)
        a = memory.action(env,actor,teacher_obs,draw)
        ratio = env.action_scale / scale
        label = a.clone()
        label[:,:6] *= env.action_scale / scale
        # 保存转换后的上一动作，避免训练时泄露教师动作尺度。
        x = obs.clone()
        x[:,59:74] = prev
        data.append(torch.cat((x,xy/.03,label,live[:,None]),1))
        predicted = student(features(obs,xy))
        a = torch.where(torch.rand_like(prob)<prob, predicted, label)
        prev = a
        env.action_scale = scale
        obs,_,t,u,f = env.step(a)
        events |= live[:,None] & torch.stack([f[k] for k in ('grasped','lifted','over_bin','released','success')],1)
        live &= ~(t|u)
        if step%100 == 99:
            print(step,events.sum(0).tolist(),flush=True)
        if not live.any(): break
    torch.save((torch.stack(data).cpu(),events.cpu(),scale.cpu()),'logs/v39/dagger.pt')
    print('DONE',len(data),events.sum(0).tolist(),flush=True)

try: run()
finally: app.close()
