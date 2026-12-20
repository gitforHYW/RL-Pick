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
    n=192
    groups=['uniform']*5+['initial','initial_live','policy','policy_live','local','thumb_fix','other_fix','control','neutral']
    if SWEEP:
        groups = ['opp'+str(i) for i in (0,40,60,70,75,80,85,90,95,100)]+['base','only_thumb','only_index','both']
    N=len(groups)*n
    env=Probe(N,device=torch.device('cuda:0'),max_steps=180,render=False,training=False,legacy_reward=29)
    env.course.sample=lambda rows:torch.ones_like(rows)
    obs=env.reset()
    # 各组使用相同的 ±6 mm 方块扰动。中心位置作为第一个样本。
    xy=torch.empty(n,2,device='cuda').uniform_(-.006,.006)
    xy[0]=0.
    env.starts[2][1,:,:2]+=xy.repeat(len(groups),1)
    env.reset_done(torch.ones_like(env.lifted))
    obs=env.initial_obs.clone()
    net=ActorCritic(92,15)
    net.load_state_dict(torch.load('logs/ppo_v29_home/run_f531do6w/model_1000.pt',weights_only=True,map_location='cpu')['model_state_dict'])
    net.cuda().eval()
    # 将历史成功定时动作的关节端点换算到 V29，以小范围随机化做可达性对照。
    ref=env.tensor([1.,.02,0.,0.,0.,0.,.05,.17,.81])
    targets=torch.empty(N,9,device='cuda').uniform_(-1.,1.)
    def block(name):
        i=groups.index(name)
        return slice(i*n,(i+1)*n)
    if SWEEP:
        # 相同偏移和其余手指，单独改变对掌。另做初始高斯探索的 2×2 对照。
        base=(.25*torch.randn(n,9,device="cuda")).tanh()
        for k in groups:
            if k.startswith('opp'):
                targets[block(k)] = ref
                targets[block(k),8] = int(k[3:])/100
            else:
                targets[block(k)] = base
                if k in ('only_thumb','both'):
                    targets[block(k),8]=.85
                if k in ('only_index','both'):
                    targets[block(k),0]=.95
    else:
        targets[block('initial')]=(.25*torch.randn(n,9,device='cuda')).tanh()
        local=(ref+.09*torch.randn(n,9,device='cuda')).clamp(-1.,1.)
        targets[block('local')]=local
        targets[block('control')]=ref
        targets[block('neutral')]=0.
        # 分别固定拇指三路、其他手指六路，剩余维度沿用同一批均匀样本。
        targets[block('thumb_fix')]=targets[:n]
        targets[block('thumb_fix'),6:]=ref[6:]
        targets[block('other_fix')]=targets[:n]
        targets[block('other_fix'),:6]=ref[:6]
    log=[]
    for t in range(112):
        a=obs.new_zeros((N,15))
        if not SWEEP and t==0:
            targets[block('policy')]=net.actor(obs[block('policy')]).tanh()[:,6:]
        if not SWEEP: targets[block('policy_live')]=net.actor(obs[block('policy_live')]).tanh()[:,6:]
        if not SWEEP: targets[block('initial_live')]=(.25*torch.randn(n,9,device='cuda')).tanh()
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
    torch.save((groups,xy.cpu(),torch.stack(log).cpu()),'logs/probe29/sweep/data.pt' if SWEEP else 'logs/probe29/data.pt')
try: main()
except Exception:traceback.print_exc();raise
finally:app.close()
