"""逐步扩大真实起始位置，全程随机偏航。沿用 V42 单模型 PPO 和最终放置奖励。"""
import time,os,json
from common43 import *
from clip43 import clip
from long import update,restore

def restore43(m):
    c,vo,_=restore()
    opt=torch.optim.Adam(m.parameters(),fused=True)
    state=torch.load('logs/v42/flat_training_140.pt',map_location='cpu',weights_only=True)
    c.load_state_dict(state['critic'])
    vo.load_state_dict(state['value_opt'])
    opt.load_state_dict(state['opt'])
    opt.param_groups[0]['lr']=4e-6
    return c,opt,vo

class Course:
    """网格覆盖 ±8 cm；核心区固定回放，外围按混合成败的格子及易错角度补样。"""
    def __init__(self):
        self.grid=torch.cartesian_prod(*[torch.arange(-8,8,device='cuda')]*2)
        self.rate=torch.full((256,),.55,device='cuda')
        self.phase=torch.ones(18,device='cuda')*.85
        self.bound=5
        self.age=0
    def draw(self,n):
        allowed=(self.grid+.5).abs().amax(1)<self.bound
        p=self.rate
        # 样本不集中在完全失败区。保留匀采底座，重点练习接近成败边界的位置。
        weight=.22+4*p*(1-p)+.28*(1-p)
        cells=torch.multinomial(weight*allowed,n,replacement=True)
        xy=(self.grid[cells]+torch.rand(n,2,device='cuda'))*.01
        xy[:n//8]=torch.rand(n//8,2,device='cuda')*.06-.03
        angle=torch.multinomial(.45+(1-self.phase),n,replacement=True)
        yaw=5*(angle+torch.rand(n,device='cuda'))-45
        yaw+=90*torch.randint(-2,2,(n,),device='cuda')
        return xy,(yaw+180)%360-180,cells,angle
    def observe(self,cells,angle,ev):
        y=ev[:,4].float()
        skip=len(y)//8
        self.rate.lerp_(self.rate.clone().scatter_reduce(0,cells[skip:],y[skip:],'mean',include_self=False),.24)
        self.phase.lerp_(self.phase.clone().scatter_reduce(0,angle,y,'mean',include_self=False),.22)
        self.age+=1

def main():
    mode=os.environ['CLIP']
    n=640
    stop=int(os.environ['UNTIL'])
    torch.manual_seed(43501)
    m=init(n)
    c,opt,vo=restore43(m)
    run.features=lambda o,x:clip(inputs(o,x,'flat'),m,mode)
    vwidth,vx,va=positions(43502,[96,128,96,320])
    course=Course()
    print('BEGIN',mode,flush=True)
    for it in range(401):
        if it:
            xy,a,cells,angle=course.draw(n)
            pose(a)
            noise=torch.randn(360,n,15,device='cuda')*run.sigma
            d,e=run.rollout([m],xy,noise,360)
            course.observe(cells,angle,e)
            count,kl=update(m,c,opt,vo,d,noise,.012,.18)
            del d
            print('TRAIN',it,course.bound,int(e[:,4].sum()),count,round(kl,6),opt.param_groups[0]['lr'],flush=True)
        end=time.time()>=stop
        if it%10==0 or end:
            pose(va)
            _,ev=run.rollout([m],vx,torch.zeros(400,n,15,device='cuda'),400)
            scores=[int(ev[vwidth==j,4].sum()) for j in (30,50,60,80)]
            neg=(vwidth==80)&(vx[:,1]<-.05)
            print('VALID',it,course.bound,scores,'neg',int(ev[neg,4].sum()),int(neg.sum()),flush=True)
            torch.save(m.state_dict(),out/f'flat_{it}.pt')
            torch.save(dict(critic=c.state_dict(),opt=opt.state_dict(),value_opt=vo.state_dict(),
                            iteration=it,mode=mode,bound=course.bound,age=course.age,rate=course.rate,
                            phase=course.phase,cuda=torch.cuda.get_rng_state()),out/f'training_{it}.pt')
            torch.save(tuple(z.cpu() for z in (vwidth,vx,va,ev)),out/f'val_{it}.pt')
            if end: break
            # 每关至少 20 轮。验证进展缓慢时，40 轮后混入下一圈，同时保留内区训练。
            level=course.bound
            score={5:scores[1]/128,6:scores[2]/96,7:scores[3]/320,8:0}[level]
            if level<8 and course.age>=20 and (score>={5:.93,6:.88,7:.69}[level] or course.age>=40):
                course.bound+=1
                course.age=0
            path=out/f'next_{it}.json'
            if path.exists():
                cfg=json.loads(path.read_text())
                opt.param_groups[0]['lr']=cfg['lr']
                print('ADJUST',it,cfg,flush=True)
    print('DONE',it,flush=True)
if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
