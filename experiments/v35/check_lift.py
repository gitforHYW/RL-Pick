"""在同一组 256 个方块起点上比较 V34 和 V35。"""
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
    torch.manual_seed(481015)
    paths = [Path("logs/ppo_v34_home/run_fp6c6naj/model_0042.pt"),Path("logs/ppo_v35_home/sweep_nnxlnd_y/after_lift_10.pt"),*sorted(folder.glob("after_lift_*.pt"))]
    assert len(paths)==7
    nets = []
    for p in paths:
        ck = torch.load(p,map_location='cpu',weights_only=True)
        assert ck['policy_version']==8 and ck['reward_version'] in (34,35) and ck['forward_lift']
        net = ActorCritic(ck['obs_dim'],ck['act_dim'])
        net.load_state_dict(ck['model_state_dict'])
        nets.append(net.cuda().eval())
    size = 256
    env = ForwardLiftEnv(size*len(nets), max_steps=ck['max_episode_steps'],
                         device=torch.device('cuda:0'),training=False,render=False,place=True)
    env.reset()
    # 新的随机种子，交错分布各模型以减小世界坐标偏差。
    env.starts[2][0,:,:2] += torch.empty(size,2,device="cuda").uniform_(-.006,.006).repeat_interleave(len(nets),dim=0)
    env.reset_done(torch.ones_like(env.lifted))
    obs = env.initial_obs.clone()
    live = torch.ones_like(env.lifted)
    frames = []
    # 首次抬升后有效夹持期间，到盒口目标的最佳距离缩短量。
    travel=torch.zeros_like(env.transport.best)
    for step in range(env.max_steps+env.course.EXTRA[0]):
        actions = torch.stack([net.actor(obs[i::len(nets)]).tanh() for i, net in enumerate(nets)],1).flatten(0,1)
        obs,rew,term,timeout,f = env.step(actions)
        end = live & (term|timeout)
        # 忽略已经终止的行。保留中心上升、最低点离桌、夹持净空三个不同口径。
        # 各模型采用同一 V35 计分标准，以每个副本的首回合统计。
        r=f['rewards']
        frames.append(torch.stack([f['grasped'],f['lifted'],f['over_bin'],f['released'],f['success'],r['carry'],r['hold'],r['drop'],rew],1)*live[:,None])
        progress = r['carry'] * env.transport.span / 24.
        travel += live * progress
        live &= ~end
    data=torch.stack(frames).view(-1,size,len(paths),9).transpose(1,2).cpu()
    for p,m in zip(paths,data.transpose(0,1)):
        print("EVAL",p.stem,m.amax(0)[:,:5].sum(0).tolist(),m.sum(0)[:,5:].mean(0).tolist(),flush=True)
    for p,d in zip(paths,travel.view(size,-1).T):
        print("DIST_MM",p.stem,1000*d.sum().item(),1000*d.max().item(),flush=True)
    torch.save(data,folder/"holdout.pt")
try:
    check()
finally:
    app.close()
