"""V46 评估真实路径顺序。仅用于训练评分与测量，不向 Actor 发送目标或动作。"""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v45'))
from reverse import *
out=Path('logs/v46')
out.mkdir(exist_ok=True,parents=True)

class PathMeter:
    def __init__(self,meter):
        self.m=meter
        self.original=meter.tr.step
        meter.tr.step=self.step
        self.clear()
    def clear(self):
        self.m.reset()
        self.path=[]
    def step(self,rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity):
        win=self.original(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity)
        # xy 相对于盒心，z 为底面距盒底的高度。有效夹持从抬起后算至完全脱手。
        held=contact & self.m.tr.lifted & ~self.m.free
        self.path.append(torch.cat([offset[:,:2],(offset[:,2]-extent[:,2]-floor)[:,None],
                              velocity[:,:3],held[:,None],self.m.free[:,None],win[:,None]],1))
        return win

def metrics(path):
    # 逐帧搜索在高位、接近中心、低速、仍持握的时刻。只奖励最好的单次进展。
    p=path[:,:,:2]
    h=path[:,:,2]
    d=p.norm(dim=-1)
    speed=path[:,:,3:5].norm(dim=-1)
    held=path[:,:,6].bool()
    win=path[:,:,8].bool().any(0)
    times=torch.arange(len(path),device=h.device)[:,None]
    idx=torch.arange(h.shape[1],device=h.device)
    last=(held*times).amax(0)
    z=h[last,idx]
    v=path[last,idx,3:6].norm(dim=-1)
    above=held&(h>=.075)
    highdist=d.masked_fill(~above,1.).amin(0)
    aligned=above&(d<=.05)&(speed<=.2)
    # 横移必须在高处完成，取得对准资格后才允许下降。记录下降区间最大水平漂移。
    first=aligned.int().argmax(0)
    after=(times>=first)&(times<=last)
    drift=(p-p[first,idx]).norm(dim=-1).masked_fill(~after,0.).amax(0)
    down=h[first,idx]-z
    valid=aligned.any(0)
    steady=valid&(drift<=.025)&(down>=.04)&(z<=.035)
    gentle=steady&(v<=.2)&win
    # 高位接近与刹车相乘，距离和速度均用连续值以便从零成功起步。
    near=torch.exp(-((d-.025).relu()/.060)**2)
    up=torch.exp(-((.082-h).relu()/.023)**2)
    brake=torch.exp(-((speed-.08).relu()/.16)**2)
    point=held*near*up*(.55+.45*brake)
    best=point.amax(0)
    height=(1-(z-.015).relu()/.075).clamp(0,1)
    slow=(1-(v-.12).relu()/.35).clamp(0,1)
    vertical=torch.exp(-((drift-.008).relu()/.027)**2)*valid
    reward=.8*best+.18*valid+win*(.32+.25*best+.36*height+.13*slow+.35*vertical*height+.25*steady+.25*gentle)
    return torch.stack([reward,win,valid,steady&win,gentle,highdist,z,v,drift,down,d[last,idx]],1)

def log(tag,r):
    won=r[:,1].bool()
    print(tag,round(float(r[:,0].mean()),4),r[:,1:5].sum(0).int().tolist(),
          [round(float(q),4) for q in r[won,5:].median(0).values] if won.any() else [],flush=True)
