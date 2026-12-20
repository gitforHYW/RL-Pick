"""四档位置范围对照，初始局部位移均独立均匀采样，单位为米。"""
import torch
from pxr import Gf
from rlpick.sim.scene import BIN_POSITION
from rlpick.envs.forward_lift_env import ForwardLiftEnv

def make_env(boxes):
    class Layout(ForwardLiftEnv):
        def _configure_boxes(self,stage,paths):
            self.boxes={}
            self.indices={}
            for i,path in enumerate(paths):
                dx,dy=boxes[i].tolist()
                pos=(BIN_POSITION[0]+dx,BIN_POSITION[1]+dy,BIN_POSITION[2])
                stage.GetPrimAtPath(path+'/BoxPlacement').GetAttribute('xformOp:translate').Set(Gf.Vec3d(*pos))
                self.boxes[path]=pos
                self.indices[path]=i
    env=Layout(len(boxes),max_steps=180,render=False,training=False,place=True,device=torch.device('cuda:0'))
    env.reset()
    idx=torch.tensor([env.indices[s.split('/PiPERAllegro')[0]] for s in env.robot.prim_paths],device='cuda')
    return env,idx

def positions(n,seed):
    g=torch.Generator().manual_seed(seed)
    limits=torch.tensor([[6,20],[12,30],[20,40],[30,50]]).repeat(n,1)/1000
    return torch.empty(n*4,4).uniform_(-1,1,generator=g)*limits.repeat_interleave(2,1)
