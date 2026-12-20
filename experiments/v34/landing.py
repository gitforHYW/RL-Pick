"""单独验证盒内落稳判据。仅测试夹具预设到盒口的阶段，不作为训练数据。"""
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
import torch
from rlpick.envs.forward_lift_env import ForwardLiftEnv

def test():
    env=ForwardLiftEnv(12,max_steps=180,render=False,device=torch.device('cuda:0'),training=False,place=True)
    env.reset()
    # 分成三组，已搬到盒口、从盒外掉落、未经过抓取直接生成在盒内。
    pos=env.reset_cube_pose.clone()
    pos[:,:3]=env.bin_position+env.origins+env.tensor([0.,0.,.13])
    pos[4:8,0]+=.21
    env._write_state(env.ids,env.reset_joints,pos)
    t=env.transport
    t.lifted[:8]=True
    t.over[:4]=t.in_delivery[:4]=True
    t.previous.copy_(pos[:,:3]-env.origins)
    live=torch.ones_like(t.over)
    placed=torch.zeros_like(live)
    for _ in range(90):
        _,_,done,_,info=env.step(env.home.new_zeros((12,15)))
        placed |= live & info['success']
        live &= ~done
    print('PLACED',placed.long().reshape(3,4).sum(1).tolist(),flush=True)
    print('OFFSET',env._state()['cube']-env.bin_position,flush=True)
    assert placed[:4].all() and not placed[4:].any()
try:test()
finally:app.close()
