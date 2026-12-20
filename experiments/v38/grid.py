"""锁定 V38 位置层、Actor 和搬运参数，对 169 个位置各做 20 次无噪声评估。"""
from pathlib import Path
import traceback
import sys
balanced="--balanced" in sys.argv
if balanced: sys.argv.remove("--balanced")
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
    folder=Path('logs/ppo_v38/grid_balanced' if balanced else 'logs/ppo_v38/grid')
    folder.mkdir(exist_ok=True,parents=True)
    ck=torch.load('logs/ppo_v38/run_bsva1dj_/model_10.pt',weights_only=True,map_location='cpu')
    net,pol,layer=ActorCritic(97,15),Persistent(),Spatial()
    for module,key in [(net,'model_state_dict'),(pol,'persistent'),(layer,'spatial')]:
        module.load_state_dict(ck[key])
        module.cuda().eval().requires_grad_(False)
    # 相同的20组盒子偏移覆盖每个格点。随机打乱环境编号，避免局部位置与世界坐标绑定。
    axis=torch.arange(-30,31,5)
    xy=torch.cartesian_prod(axis,axis).repeat_interleave(20,0)
    boxes=torch.empty(20,2).uniform_(-.05,.05).repeat(169,1)
    if balanced:
        # 按 4×5 个等面积小区的中心取点，使两轴均值严格为零。
        boxes=torch.cartesian_prod(torch.linspace(-.0375,.0375,4),torch.linspace(-.040,.040,5)).repeat(169,1)
        torch.manual_seed(127878)
    perm=torch.randperm(len(xy))
    env,idx=make_env(boxes[perm])
    order=perm.cuda()[idx]
    env.starts[2][0,:,:2]+=xy.cuda()[order]*.001
    env.reset_done(torch.ones_like(env.lifted))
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
    torch.save((xy,boxes,events[rev].cpu(),peak[rev].cpu(),travel[rev].cpu()),folder/'results.pt')
    print('FROZEN_OK',flush=True)
try:run()
except Exception:traceback.print_exc()
finally:app.close()
