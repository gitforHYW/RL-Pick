"""在同一批方块初始位置上评估 V32。每个检查点各运行 25 个完整回合。"""
from pathlib import Path
import csv
import sys
folder = Path(sys.argv.pop(1))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import torch
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.ppo.actor_critic import ActorCritic


@torch.no_grad()
def check():
    torch.manual_seed(9381)
    paths = [Path('logs/ppo_v32_home/run_ag8jtyoh/model_0434.pt'),folder/'model_0467.pt']
    nets = []
    for p in paths:
        ck = torch.load(p,map_location='cpu',weights_only=True)
        assert ck['policy_version']==8 and ck['reward_version'] == 32 and ck['forward_lift']
        net = ActorCritic(ck['obs_dim'],ck['act_dim'])
        net.load_state_dict(ck['model_state_dict'])
        nets.append(net.cuda().eval())
    # 方块 X、Y 各取五个位置，覆盖与训练相同的正负 6 毫米范围。
    size = 512
    env = ForwardLiftEnv(size*len(nets), max_steps=ck['max_episode_steps'],
                         device=torch.device('cuda:0'),training=False,render=False,place=True)
    env.reset()
    coords = torch.linspace(-.006,.006,10,device='cuda')
    env.starts[2][0,:,:2] += torch.empty(size,2,device="cuda").uniform_(-.006,.006).repeat(len(nets),1)
    env.reset_done(torch.ones_like(env.lifted))
    obs = env.initial_obs.clone()
    live = torch.ones_like(env.lifted)
    frames = []
    extra=[]
    for step in range(372):
        actions = torch.cat([net.actor(part[:,:92]).tanh() for net,part in zip(nets,obs.split(size))])
        obs,rew,term,timeout,f = env.step(actions)
        # 同一批物理动作，截断到首次抬升以便同旧版比较。只分析第467轮。
        s=env._state()
        from rlpick.envs.opposition import directed_potential,pad_directions
        q=env.robot.get_link_transforms()[:,env.tip_ids,3:]
        old=directed_potential(f['gap'],env._finger_pads()-s['cube'][:,None],pad_directions(q,env.pad_axes))
        extra.append(dict(xy=s["cube"][:,:2]-env.scorer.base[:,:2], old=old, live=live.clone(),
                          lifted=f["lifted"], terminal=term,contact=f["pinch_contact"],h=f["clearance"],**f['rewards']))
        live &= ~(term|f["lifted"])
    torch.save({k:torch.stack([b[k][size:] for b in extra]).cpu() for k in extra[0]},'logs/v34_check/audit.pt')
try:check()
finally:app.close()
