"""从 V41 单 Actor、Critic 和优化器恢复，独立比较两条训练路线。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v41"))
import time
from yaw import run,pose,start,folder,encode,torch,app
from long import update,restore,deepcopy

def restore_branch(first,lr):
    m=deepcopy(first)
    c,vo,_=restore()
    opt=torch.optim.Adam(m.parameters(),fused=True)
    state=torch.load('logs/v41/fast_training_120.pt',map_location='cpu',weights_only=True)
    c.load_state_dict(state['critic'])
    vo.load_state_dict(state['value_opt'])
    opt.load_state_dict(state['opt'])
    opt.param_groups[0]['lr']=lr
    return m,c,opt,vo

def save(branch,tag,it,mode):
    m,c,opt,vo=branch
    torch.save(m.state_dict(),folder/f'{tag}_{it}.pt')
    torch.save(dict(critic=c.state_dict(),opt=opt.state_dict(),value_opt=vo.state_dict(),
                    encoding=mode,iteration=it,cuda=torch.cuda.get_rng_state()),folder/f'{tag}_training_{it}.pt')

def draw(n,seed):
    # 验证按角度绝对值分为三层，单独保留零角度回归检查。
    rng=torch.Generator(device='cuda').manual_seed(seed)
    xy=torch.rand(n,2,generator=rng,device='cuda')*.06-.03
    degrees=torch.rand(n,generator=rng,device='cuda')*90-45
    degrees[:n//8]=0
    return xy,degrees

def scores(ev,degrees):
    masks=[degrees!=0,degrees==0,(degrees.abs()<=15)&(degrees!=0),
           (degrees.abs()>15)&(degrees.abs()<=30),degrees.abs()>30]
    return [round(ev[mask,4].float().mean().item()*100,2) for mask in masks]

from encoding import inputs
import os

def main():
    n=384
    torch.manual_seed(42701)
    first=start(n*2)
    modes=['flat','wave']
    branches=[restore_branch(first,4e-6) for _ in modes]
    actors=[b[0] for b in branches]
    run.features=lambda obs,xy:torch.cat([inputs(o,x,m) for o,x,m in zip(obs.chunk(2),xy.chunk(2),modes)])
    val,angles=draw(n,42201)
    # 18 个角度分箱，每个宽 5 度。探索结果表明正向 15 至 40 度最困难。
    centers=torch.arange(-42.5,45,5,device='cuda')
    rates=torch.where((centers>=15)&(centers<40),.4,.94)
    stop=int(os.environ['UNTIL'])
    for it in range(201):
        if it:
            # 保留均匀抽样底座，重点采集近期失败多的角度。两个对照组使用完全相同的样本。
            idx=torch.multinomial(.25+(1-rates)*1.6,n,replacement=True)
            yaw=centers[idx]+5*(torch.rand(n,device='cuda')-.5)
            yaw[:n//12]=0
            xy=torch.rand(n,2,device='cuda')*.06-.03
            noise=torch.randn(360,n,15,device='cuda')*run.sigma
            pose(yaw.repeat(2))
            d,e=run.rollout(actors,xy.repeat(2,1),noise.repeat(1,2,1),360)
            use=slice(n//12,None)
            p=e.view(2,n,5)[:,:,4].float().mean(0)
            rates.lerp_(rates.clone().scatter_reduce(0,idx[use],p[use],'mean',include_self=False),.25)
            for j,(m,c,opt,vo) in enumerate(branches):
                count,kl=update(m,c,opt,vo,d[:,j*n:(j+1)*n],noise,.012,.18)
                print('TRAIN',it,modes[j],int(e[j*n:(j+1)*n,4].sum()),count,round(kl,5),opt.param_groups[0]['lr'],flush=True)
            del d
        end=time.time()>=stop
        if it%10==0 or end:
            pose(angles.repeat(2))
            _,ev=run.rollout(actors,val.repeat(2,1),torch.zeros(400,2*n,15,device='cuda'),400)
            for mode,b,r in zip(modes,branches,ev.chunk(2)):
                save(b,mode,it,mode)
                print('VALID',it,mode,scores(r,angles),flush=True)
            torch.save((val.cpu(),angles.cpu(),ev.cpu(),rates.cpu()),folder/f'validation_{it}.pt')
            # 可在每次验证后按实际结果调整后续训练学习率和角度权重。
            spec=folder/f'next_{it}.json'
            if spec.exists():
                import json
                cfg=json.loads(spec.read_text())
                for b,lr in zip(branches,cfg['lr']):
                    b[2].param_groups[0]['lr']=lr
                print('ADJUST',it,cfg,flush=True)
            if end: break
    print('DONE',it,flush=True)

if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
