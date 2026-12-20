"""在同一批方块初始位置上评估 V27。每个检查点各运行 25 个完整回合。"""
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
    torch.manual_seed(377)
    paths = sorted(folder.glob('model_*.pt'))
    nets = []
    for p in paths:
        ck = torch.load(p,map_location='cpu',weights_only=True)
        assert ck['reward_version'] == 27 and ck['forward_lift']
        net = ActorCritic(ck['obs_dim'],ck['act_dim'])
        net.load_state_dict(ck['model_state_dict'])
        nets.append(net.cuda().eval())
    # 方块 X、Y 各取五个位置，覆盖与训练相同的正负 6 毫米范围。
    size = 25
    env = ForwardLiftEnv(size*len(nets), max_steps=ck['max_episode_steps'],
                         device=torch.device('cuda:0'),training=False,render=False)
    env.reset()
    coords = torch.linspace(-.006,.006,5,device='cuda')
    env.starts[2][0,:,:2] += torch.cartesian_prod(coords,coords).repeat(len(nets),1)
    env.reset_done(torch.ones_like(env.lifted))
    obs = env.initial_obs.clone()
    live = torch.ones_like(env.lifted)
    frames = []
    for step in range(env.max_steps+env.course.EXTRA[0]):
        actions = torch.cat([net.actor(part).tanh() for net,part in zip(nets,obs.split(size))])
        obs,rew,term,timeout,f = env.step(actions)
        end = live & (term|timeout)
        # 忽略已经终止的行。保留中心上升、最低点离桌、夹持净空三个不同口径。
        frames.append(torch.stack([live,end,f['gap'],f['pair'],f['rise'],f['clearance'],f['grasp_clearance'],
                                   f['contact_steps'],f['table_supported'],f['lifted'],f['goals'][:,0],
                                   actions[:,2],rew],dim=-1))
        live &= ~end
    assert not live.any()
    rows=[]
    for path,b in zip(paths,torch.stack(frames).cpu().split(size,1)):
        valid,end,gap,pair,rise,air,held,steps,table,ok,ready,z,rew = b.unbind(2)
        def peak(v):
            return (v*valid).amax(0)
        rows.append(dict(update=int(path.stem.split('_')[1]),n=size,success=int((ok*end).sum()),
                         ready=int((ready*end).sum()),ever_hold=int((peak(steps)>=15).sum()),
                         end_hold=int(((steps>=15)*end).sum()),max_hold=int(peak(steps).max()),
                         mean_peak_rise_mm=1000*peak(rise).mean().item(),peak_rise_mm=1000*peak(rise).max().item(),
                         peak_clearance_mm=1000*peak(air).max().item(),peak_held_mm=1000*peak(held).max().item(),
                         gap_mm=1000*(gap*end).sum().item()/size, pair_mm=1000*(pair*end).sum().item()/size,
                         table_count=int(peak(table).sum()),table_seconds=float((table*valid).sum())/30/size,
                         mean_down_on_table=float((z*table*valid).sum()/(table*valid).sum().clamp_min(1)),
                         discounted_return=float((rew*valid*.997**torch.arange(len(b))[:,None]).sum(0).mean())))
    with (folder/'grid.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('GRID',len(rows)*size,flush=True)

try:
    check()
finally:
    app.close()
