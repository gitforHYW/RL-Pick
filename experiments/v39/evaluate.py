"""独立新位置的配对评估。每个位置分配给教师和各档学生，每个副本只记录首回合。"""
import csv
from pathlib import Path
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
import torch
from base import make_env
from student import Student, features
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Memory, Persistent
from rlpick.ppo.spatial import Spatial, OffsetActor


@torch.no_grad()
def run():
    folder = Path('logs/v39')
    names = ['teacher','student_4000','student_8000','student_16000']
    size = 512
    n = size * len(names)
    # 测试位置用独立 CPU 随机数生成器，避免受环境内其他随机采样影响。
    points = torch.rand(size,2,generator=torch.Generator().manual_seed(93971))*.06-.03
    env,_ = make_env(torch.tensor([[.0375,.020]]).repeat(n,1))
    xy = points.cuda()
    env.starts[2][0,:,:2] += xy.repeat(len(names),1)
    env.reset_done(torch.ones_like(env.lifted))
    obs = env.initial_obs.clone()
    ck = torch.load('logs/ppo_v38/run_bsva1dj_/model_10.pt',map_location='cpu',weights_only=True)
    net, pol, layer = ActorCritic(97,15), Persistent(), Spatial()
    for m,k in zip((net,pol,layer),('model_state_dict','persistent','spatial')):
        m.load_state_dict(ck[k])
        m.cuda().eval()
    memory = Memory(env)
    bias,draw = layer.commands(layer.features(env),pol.sample(n,False)*pol.scale)
    actor = OffsetActor(net,bias)
    students = []
    for name in names[1:]:
        student = Student().cuda().eval()
        student.load_state_dict(torch.load(folder/(name+'.pt'),weights_only=True))
        students.append(student)
    live = torch.ones_like(env.lifted)
    events = live.new_zeros(n,5)
    keys = ('grasped','lifted','over_bin','released','success')
    for step in range(732):
        # 教师只保留首组输出。学生组的全部 15 维动作和 6 维尺度均独立覆盖。
        a = memory.action(env,actor,obs,draw)
        for i,student in enumerate(students,1):
            group = slice(size*i,size*(i+1))
            env.action_scale[group] = student.scale
            a[group] = student(features(obs[group],xy))
        obs,_,t,u,f = env.step(a)
        events |= live[:,None] & torch.stack([f[k] for k in keys],1)
        live &= ~(t|u)
        if step%100==99:
            print(step,events.view(-1,size,5).sum(1).tolist(),flush=True)
        if not live.any(): break
    with (folder/'evaluation.csv').open('w') as file:
        writer = csv.writer(file)
        writer.writerow(['model','dx','dy',*keys])
        for name,ev in zip(names,events.cpu().view(-1,size,5)):
            print(name,ev.sum(0).tolist(),flush=True)
            writer.writerows([[name,*p,*v] for p,v in zip(points.tolist(),ev.int().tolist())])


try: run()
finally: app.close()
