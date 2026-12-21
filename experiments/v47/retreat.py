"""撤离测量和成功判定，训练与回放共用。长度为米，速度为米每秒。"""
import torch

class Retreat:
    def __init__(self,e):
        self.e=e
        self.n=e.num_envs
        self.device=e.home.device
        self.reset_all()
        # 保留原稳定放置计算，但将本任务的终止延长到撤离检查结束。
        original=e.transport.step
        def observe(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity):
            placed=original(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity)
            self.measure(cube,force,placed,rim,offset)
            # 不提前向旧任务报成功，避免在手指撤离前复位。
            return torch.zeros_like(placed)
        e.transport.step=observe

    def reset_all(self):
        self.origin=torch.zeros(self.n,3,device=self.device)
        self.delta=self.origin.clone()
        self.block=self.origin.clone()
        self.age=torch.zeros(self.n,dtype=torch.long,device=self.device)
        self.placed=self.age.bool()
        self.again=self.age.bool()
        self.clear=self.age.clone()
        self.motion=self.origin[:,0].clone()
        self.drift=self.motion.clone()
        self.hits=self.age.clone()
        self.success=self.age.bool()
        self.pad=self.motion.clone()

    def reset(self,mask):
        for v in vars(self).values():
            if isinstance(v,torch.Tensor): v[mask]=0

    def measure(self,cube,force,placed,rim,offset):
        e=self.e
        hand=e.robot.get_link_transforms()[:,e.palm,:3]-e.origins
        released=e.transport.released
        first=released&(self.age==0)
        self.origin[first]=hand[first]
        self.block[first]=cube[first]
        self.age+=released.long()
        self.delta=torch.where(released[:,None],hand-self.origin,0.)
        hit=released&(force>.05).any(1)
        self.hits+=hit.long()
        self.again|=hit
        self.placed|=placed
        # 手指最低指腹中心高过盒沿至少一厘米；横移和方块滑动用全程最大值。
        self.pad=e._finger_pads()[:,:,2].amin(1)-(cube[:,2]-offset[:,2]+rim)
        self.motion=torch.maximum(self.motion,torch.where(released,(cube-self.block)[:,:2].norm(dim=1),0.))
        self.drift=torch.maximum(self.drift,self.delta[:,:2].norm(dim=1))
        ready=placed&(self.delta[:,2]>=.08)&(self.pad>.01)&~hit
        self.clear=torch.where(ready,self.clear+1,0)
        self.success|=(self.clear>=6)&~self.again&(self.motion<=.010)&(self.drift<.06)

    def state(self):
        return torch.cat([self.age.gt(0)[:,None],self.delta/.1],1)

    def record(self):
        return torch.stack([self.placed,self.age>0,self.again,self.motion,self.delta[:,2],
                 self.pad,self.drift,self.hits,self.clear,self.success],1)
