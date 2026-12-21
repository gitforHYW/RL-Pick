"""减小探索尺度，从最佳检查点续训。验证集固定，测试集独立。"""
from fit import *
@torch.no_grad()
def refine():
    n=1536
    m,e,g=model(n)
    sd=torch.load(out/'actor_best.pt',weights_only=True,map_location='cuda')['context']
    sd['yaw']=torch.load(out/'selected.pt',weights_only=True,map_location='cuda')[-1]
    vx,va=samples(n,48100)
    best=-1
    for i in range(13):
        if i%4==0:
            v=episode(m,e,g,vx,va,predict(coordinates(vx,va),sd))
            val=float(reward(v).mean())
            print('VALID',i,val,[q.sum(0).int().tolist() for q in v.chunk(4)],flush=True)
            torch.save((vx,va,v),out/f'fine{i}.pt')
            torch.save(dict(actor=m.state_dict(),context=sd),out/f'actor_f{i}.pt')
            if val>best:
                best=val
                torch.save(dict(actor=m.state_dict(),context=sd),out/'actor_final.pt')
        if i==12:break
        x,a=samples(n,48400+i)
        p=coordinates(x,a)
        scale=x.new_tensor([.084,.084,.011,.009,.015])*(1-.5*i/12)
        noise=torch.randn(n,5,device='cuda')*scale
        noise[:n//4,2:]*=.35
        b=predict(p,sd)+noise*strength(p)
        r=episode(m,e,g,x,a,b)
        grad=update(sd,p[n//4:],noise[n//4:],r[n//4:])
        sd['coef']+=1.15*grad
        # 中心区只更新同一行角度特征，避免稀疏数据把无关的位置扰乱。
        y=reward(r[:n//4])
        sd['yaw']+=.8*((y-y.mean())[:,None]*noise[:n//4]).mean(0)/y.std().clamp_min(.1)
        print('FINE',i+1,r.sum(0).int().tolist(),flush=True)
if __name__=='__main__':
    try:refine()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:app.close()
