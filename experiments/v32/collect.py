"""仅诊断指腹几何。固定手腕，30 步后统一上抬；不写入 PPO。"""
import sys
import os
PERTURB = os.getenv("PERTURB") == "1"
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
import torch, traceback
from rlpick.envs.forward_lift_env import ForwardLiftEnv
from rlpick.envs.parallel_pick_place_env import rotate
from pxr import Usd,UsdGeom,UsdPhysics
import omni.usd

class Probe(ForwardLiftEnv):
    def _reset_poses(self):
        return [self.tensor(self.waypoints["home"]),self.tensor([-.305,1.7574,-.56,.67,-1.21,2.061])]

@torch.no_grad()
def run():
    torch.manual_seed(int(os.getenv('TRIAL_SEED',3209 if PERTURB else 3201)))
    n=256
    N=8*n
    e=Probe(N,device=torch.device('cuda:0'),max_steps=180,render=False,training=False,legacy_reward=31)
    e.course.sample=lambda rows:torch.ones_like(rows)
    e.reset()
    stage=omni.usd.get_context().get_stage()
    for p in Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0'),Usd.TraverseInstanceProxies()):
        name=str(p.GetPath())
        if ('index_link_3' in name or 'thumb_link_3' in name) and p.HasAPI(UsdPhysics.CollisionAPI):
            print('MESH',name,p.GetTypeName(),flush=True)
            if p.IsA(UsdGeom.Mesh):
                link=next(a for a in p.GetPath().GetPrefixes() if str(a).endswith('_link_3'))
                mat=UsdGeom.XformCache().ComputeRelativeTransform(p,stage.GetPrimAtPath(link))[0]
                pts=torch.tensor([tuple(mat.Transform(v)) for v in UsdGeom.Mesh(p).GetPointsAttr().Get()])
                print('BOUNDS',pts.amin(0),pts.amax(0),flush=True)
    xy=torch.empty(n,2,device='cuda').uniform_(-.006,.006)
    e.starts[2][1,:,:2]+=xy.repeat(8,1)
    e.reset_done(torch.ones_like(e.lifted))
    # 原控制空间，直接给绝对手形目标，避免动作重映射混入对照。
    u=torch.empty(N,9,device='cuda').uniform_(-1.,1.)
    ref=e.tensor([1.,.02,0.,0.,0.,0.,.05,.17,.81])
    for i,scale in enumerate([.03,.09,.18,.32]):
        u[i*n:(i+1)*n]=(ref+scale*torch.randn(n,9,device='cuda')).clamp(-1.,1.)
    u[4*n:5*n]=ref
    u[4*n:5*n,8]=torch.rand(n,device='cuda')
    u[5*n:6*n,8]=.90
    u[6*n:7*n,0]=.95
    def command(a):
        from rlpick.envs.policy_io import absolute_finger_targets
        return absolute_finger_targets(u,e.targets[:,e.fingers],e.channels,e.neutral,e.minus,e.plus)
    e._finger_targets=command
    a=e.home.new_zeros(N,15)
    # 独立检验时，在闭合初期对手腕施加随机三轴转动指令，幅度上限每步约 0.009 rad。
    twist = torch.empty(N,3,device="cuda").uniform_(-1.,1.)
    seen=[]
    for t in range(112):
        if PERTURB:
            a[:,3:6] = twist if t<14 else 0.
        a[:,2]=.55 if 30<=t<95 else 0.
        _,_,_,_,f=e.step(a)
        s=e._state()
        q=e.robot.get_link_transforms()[:,e.tip_ids,3:]
        seen.append(dict(rel=e._finger_pads()-s['cube'][:,None],q=q,force=s['force_vectors'],gap=f['gap'],h=f['contact_steps'],ok=f['lifted'],table=f['table_supported']))
    torch.save({k:torch.stack([x[k] for x in seen]).cpu() for k in seen[0]},os.getenv('TRIAL_PATH','logs/orientation/perturb.pt') if PERTURB else 'logs/orientation/physics.pt')
try:run()
except Exception:traceback.print_exc();raise
finally:app.close()
