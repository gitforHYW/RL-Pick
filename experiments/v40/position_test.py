"""冻结指定的 V40 学生，配对测试四档初始方块位置。单位为米。"""
import csv
import os
from pathlib import Path
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
import torch
from student import Student, features
from rlpick.envs.forward_lift_env import ForwardLiftEnv

checkpoint = Path(os.environ.get('POSITION_CHECKPOINT', 'logs/v40/continuation/final_mc_26.pt'))
folder = Path(os.environ.get('POSITION_RESULTS', 'logs/v40/continuation'))
folder.mkdir(parents=True,exist_ok=True)


@torch.no_grad()
def evaluate():
    # 独立种子，每个位置向量依次缩放到四个正方形，打乱物理副本顺序。
    rng = torch.Generator().manual_seed(4052601)
    pairs = 1024
    unit = torch.rand(pairs, 2, generator=rng)*2-1
    span, pair = torch.cartesian_prod(torch.tensor([30,50,80,120]),torch.arange(pairs)).T
    n = len(pair)
    order = torch.randperm(n,generator=rng)
    xy = (unit[pair]*span[:,None]/1000)[order].cuda()
    model = Student().cuda().eval()
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(state)
    env = ForwardLiftEnv(n,max_steps=180,render=False,training=False,place=True,
                         device=torch.device('cuda'),fixed_box_offset=(.0375,.020))
    env.reset()
    origin = env.starts[2][0,:,:2].clone()
    env.starts[2][0,:,:2] += xy
    live = torch.ones_like(env.lifted)
    env.reset_done(live)
    # 核对复位后实际局部坐标，只改变 XY，保留原模型特征缩放。
    assert torch.allclose(env.reset_cube_pose[:,:2]-env.origins[:,:2],origin+xy,atol=2e-5)
    obs = env.initial_obs.clone()
    env.action_scale = model.scale.clone()
    keys = ('grasped','lifted','over_bin','released','success')
    events = live.new_zeros(n,len(keys))
    reverse = order.argsort().cuda()
    for step in range(732):
        obs,_,term,timeout,info = env.step(model(features(obs,xy)))
        events |= live[:,None] & torch.stack([info[k] for k in keys],1)
        live &= ~(term|timeout)
        if step in (199,349,499,731):
            print('STEP',step+1,events[reverse].view(4,pairs,5).sum(1).tolist(),flush=True)
        if not live.any(): break
    assert all(torch.equal(value.cpu(),state[k]) for k,value in model.state_dict().items())
    with (folder/'position_test.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['range_mm','pair','dx_m','dy_m',*keys])
        for width,i,pos,ev in zip(span.tolist(),pair.tolist(),xy[reverse].tolist(),events[reverse].int().tolist()):
            writer.writerow([width,i,*pos,*ev])
    print('DONE', n,flush=True)


try: evaluate()
finally: app.close()
