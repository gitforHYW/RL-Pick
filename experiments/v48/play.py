"""单 Actor 循环回放。仅在环境复位时修改初始位置和偏航，策略使用与训练一致的输入。"""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v39'))
parser=argparse.ArgumentParser()
parser.add_argument('checkpoint',type=Path)
parser.add_argument('--size',type=int,default=9)
parser.add_argument('--range-mm',type=float,default=30)
parser.add_argument('--yaw',type=float,help='固定偏航角（度），省略时随机转一整圈')
parser.add_argument('--seed',type=int,default=43610)
parser.add_argument('--headless',action='store_true')
parser.add_argument('--episodes',type=int,default=0)
args=parser.parse_args()
mode=args.checkpoint.stem.split('_')[0]
if mode!='actor' or 'training' in args.checkpoint.stem:
    parser.error('请选择 V48 的 actor_*.pt 权重')
from isaacsim import SimulationApp
app=SimulationApp({'headless':args.headless})
import torch
from student import Student
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v42'))
from encoding import inputs
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v43'))
from clip43 import clip
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v46'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v47'))
from actor47 import Actor47
from context48 import coordinates,predict,act
from retreat import Retreat
from rlpick.envs.forward_lift_env import ForwardLiftEnv

@torch.no_grad()
def play():
    m=Actor47().cuda().eval()
    sd=torch.load(args.checkpoint,map_location='cuda',weights_only=True)
    m.extra=sd['actor']['extra']
    m.load_state_dict(sd['actor'])
    bias=m.center.new_zeros(args.size,14 if 'grip' in sd['context'] else 5)
    e=ForwardLiftEnv(args.size,max_steps=180,render=not args.headless,training=False,
                     place=True,device=torch.device('cuda:0'),fixed_box_offset=(.0375,.020))
    e.reset()
    e.action_scale=m.scale.clone()
    if not args.headless: e.frame_camera()
    origin=e.starts[2][0,:,:2].clone()
    xy=torch.zeros_like(origin)
    rng=torch.Generator().manual_seed(args.seed)
    obs=e.initial_obs.clone()
    done=torch.ones_like(e.lifted)
    meter=Retreat(e)
    count=success=clean=0
    while app.is_running():
        tick=time.monotonic()
        if done.any():
            n=int(done.sum())
            xy[done]=((torch.rand(n,2,generator=rng)*2-1)*args.range_mm/1000).cuda()
            yaw=torch.rand(n,generator=rng)*360-180
            if args.yaw is not None: yaw.fill_(args.yaw)
            half=yaw.cuda().deg2rad()/2
            e.starts[2][0,done,:2]=origin[done]+xy[done]
            e.starts[3][0,done,:2]=0
            e.starts[3][0,done,2]=half.sin()
            e.starts[3][0,done,3]=half.cos()
            bias[done]=predict(coordinates(xy[done],yaw.cuda()),sd["context"])
            e.reset_done(done)
            meter.reset(done)
            obs[done]=e.initial_obs[done]
        obs,_,term,timeout,info=e.step(act(m,clip(inputs(obs,xy,'flat'),m,'a3'),meter.state(),bias,e.transport.lifted))
        done=term|timeout|(meter.age>=60)
        if done.any():
            count+=int(done.sum())
            success+=int(meter.placed[done].sum())
            clean+=int((done & (meter.age>=60) & (meter.clear>=6) & ~meter.again & (meter.motion<=.01) & (meter.drift<.06)).sum())
            print(f'累计稳定放置 {success}/{count}  严格撤离 {clean}/{count}',flush=True)
            if args.episodes and count>=args.episodes: break
        if not args.headless: time.sleep(max(0,1/30-time.monotonic()+tick))

try: play()
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally: app.close()
