"""独立诊断。固定同一张手起点，手部使用 V29 的真实控制器，随后统一发送向上的末端指令。"""
from pathlib import Path
import torch
SWEEP = __import__("os").getenv("SWEEP") == "1"
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.ppo.actor_critic import ActorCritic
import traceback

class Probe(ForwardLiftEnv):
    def _reset_poses(self):
        # 先让方块落稳，再在方块移开时测量张手姿态，沿用早期物理实验标定的参考点。
        return [self.tensor(self.waypoints['home']),self.tensor([-.305,1.7574,-.56,.67,-1.21,2.061])]

@torch.no_grad()
def main():
    torch.manual_seed(929)
    from rlpick.envs.policy_io import remap_grasp_channels
    n=96
    groups=['old','std_only','map_only','both','old_live','both_live']
    N=n*len(groups)
    # 使用 V29 物理接口，在输入端显式选择映射，避免重复映射。
    env=Probe(N,device=torch.device('cuda:0'),max_steps=180,render=False,training=False,legacy_reward=29)
    env.course.sample=lambda rows:torch.ones_like(rows)
    obs=env.reset()
    # 各组使用相同的 ±6 mm 方块扰动。中心位置作为第一个样本。
    xy=torch.empty(n,2,device='cuda').uniform_(-.006,.006)
    xy[0]=0.
    env.starts[2][1,:,:2]+=xy.repeat(len(groups),1)
    env.reset_done(torch.ones_like(env.lifted))
    obs=env.initial_obs.clone()
    fixed=torch.randn(n,9,device='cuda')
    log=[]
    for t in range(112):
        live=torch.randn_like(fixed)
        # 固定目标和逐帧独立动作分开比较。每组共享同一组标准正态样本和偏移。
        low=(.25*fixed).tanh()
        high=(.35*fixed).tanh()
        targets=torch.cat([low,high,remap_grasp_channels(low),remap_grasp_channels(high),
                           (.25*live).tanh(),remap_grasp_channels((.35*live).tanh())])
        a=obs.new_zeros((N,15))
        a[:,6:]=targets
        # 30 步夹持，再以统一的 +Z 指令抬升，最后保持。全程不绑定物体。
        if 30<=t<95:
            a[:,2]=.55
        obs,r,term,timeout,f=env.step(a)
        s=env._state()
        log.append(torch.cat([s['force'],f['contact_steps'][:,None],f['grasp_clearance'][:,None],
                              f['lifted'][:,None],f['table_supported'][:,None],f['clearance'][:,None],
                              s['palm'][:,2:3],targets.clone()],1))
        if t in (0,29,94,111):print('STEP',t,flush=True)
    torch.save((groups,xy.cpu(),torch.stack(log).cpu()),'logs/probe30/data.pt')
try: main()
except Exception:traceback.print_exc();raise
finally:app.close()
