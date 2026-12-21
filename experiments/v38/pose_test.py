"""固定盒子，对同一批位置分别旋转方块。只统计首回合，模型全程冻结。"""
from pathlib import Path
import sys
relative="--relative" in sys.argv
if relative: sys.argv.remove("--relative")
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
import torch
from base import make_env
from rlpick.ppo.actor_critic import ActorCritic
from rlpick.ppo.persistent import Persistent,Memory
from rlpick.ppo.spatial import Spatial,OffsetActor

@torch.no_grad()
def run():
    torch.manual_seed(120712)
    folder=Path('logs/ppo_v38/pose_relative' if relative else 'logs/ppo_v38/pose_test')
    folder.mkdir(exist_ok=True,parents=True)
    ck=torch.load('logs/ppo_v38/run_bsva1dj_/model_10.pt',weights_only=True,map_location='cpu')
    net,pol,layer=ActorCritic(97,15),Persistent(),Spatial()
    for module,key in [(net,'model_state_dict'),(pol,'persistent'),(layer,'spatial')]:
        module.load_state_dict(ck[key])
        module.cuda().eval().requires_grad_(False)
    # 每档复用同一批归一化偏移，便于配对比较。90 度用于检查正方体旋转对称性。
    span,yaw,sample=torch.cartesian_prod(torch.tensor([30,50,80,120]),torch.tensor([0,15,-15,30,-30,45,90]),torch.arange(112)).T
    xy=torch.rand(112,2)[sample].mul(2).sub(1)*span[:,None]
    if relative:
        # 只复测最熟悉的位置范围，保留相同的 112 组位置。
        keep=span==30
        span,yaw,sample,xy=[v[keep] for v in (span,yaw,sample,xy)]
    boxes=torch.tensor([.0375,.020]).repeat(len(xy),1)
    perm=torch.randperm(len(xy))
    env,idx=make_env(boxes[perm])
    order=perm.cuda()[idx]
    env.starts[2][0,:,:2]+=xy.cuda()[order]*.001
    # PhysX 的四元数顺序是 xyzw，绕世界竖轴旋转半角写入 z 和 w。
    pose=env.starts[3][0]
    print("BASE",pose[0].tolist(),flush=True)
    assert pose[:,:2].abs().max()<1e-4
    angle=yaw.cuda()[order]*torch.pi/360
    pose[:,0:2]=0
    pose[:,2]=angle.sin()
    pose[:,3]=angle.cos()
    env.reset_done(torch.ones_like(env.lifted))
    assert torch.allclose(env.reset_cube_pose[:,5],angle.sin(),atol=1e-5)
    obs=env.initial_obs.clone()
    memory=Memory(env)
    bias,draw=layer.commands(layer.features(env),pol.sample(len(idx),False)*pol.scale)
    actor=OffsetActor(net,bias)
    live=torch.ones_like(env.lifted)
    events=live.new_zeros(len(idx),7)
    peak=env.steps.new_zeros(len(idx))
    travel=obs.new_zeros(len(idx))
    origin=env.reset_cube_pose[:,:2]-env.origins[:,:2]
    for step in range(732):
        pre=live & ~events[:,1]
        if relative:
            # 仅在策略观测中消除初始偏航角，物理碰撞、计分和之后的转动照常保留。
            # 51:55 是 wxyz 四元数。右乘初始偏航的逆旋转，得到相对初始方向的变化。
            obs=obs.clone()
            w,x,y,z=obs[:,51:55].unbind(1)
            c,b=angle.cos(),angle.sin()
            obs[:,51:55]=torch.stack((w*c+z*b,x*c-y*b,y*c+x*b,z*c-w*b),1)
            if step==0:
                assert (obs[:,51:55]-obs.new_tensor([1,0,0,0])).abs().max()<1e-5
        obs,_,t,u,f=env.step(memory.action(env,actor,obs,draw))
        # 只在抬升前记录对捏、桌面支撑和方块最大水平移动，作为诊断线索。
        peak=torch.maximum(peak,pre*f['contact_steps'])
        pos=env.cube.get_transforms()[env.cube_rows,:2]-env.origins[:,:2]
        travel=torch.maximum(travel,pre*(pos-origin).norm(dim=1))
        events[:,:5]|=live[:,None]&torch.stack([f[key] for key in ('grasped','lifted','over_bin','released','success')],1)
        events[:,5:]|=pre[:,None]&torch.stack([f['pinch_contact'],f['table_supported']],1)
        live &= ~(t|u)
        if step in [299,439,731]:
            print('GRID',step+1,events.sum(0).tolist(),flush=True)
    for module,key in [(net,'model_state_dict'),(pol,'persistent'),(layer,'spatial')]:
        assert all(torch.equal(v.cpu(),ck[key][name]) for name,v in module.state_dict().items())
    rev=order.argsort()
    torch.save((span,yaw,sample,xy,events[rev].cpu(),peak[rev].cpu(),travel[rev].cpu()),folder/'results.pt')
    print('FROZEN_OK',flush=True)
try:run()
finally:app.close()
