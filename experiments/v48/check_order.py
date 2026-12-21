"""对候选做同起点、同角度的配对筛选。"""
from fit import *
from strict import stages
@torch.no_grad()
def check():
    n,k=10,256
    m,e,g=model(n*k)
    data=torch.load(out/'actor_final.pt',map_location='cuda',weights_only=True)
    sd=data['context']
    torch.manual_seed(48783)
    x=(torch.rand(k,2,device='cuda')*.06-.03).repeat(n,1)
    a=(18+11*torch.rand(k,device='cuda')+90*torch.randint(-2,2,(k,),device='cuda')).repeat(n)
    p=coordinates(x,a)
    pop=[torch.load(out/f'ordered{i}.pt',map_location='cuda',weights_only=True)[-1] for i in range(2,10)]
    pop=torch.stack([pop[0]*0]+pop+[torch.stack(pop[3:]).mean(0)])
    old=torch.nn.functional.pad(predict(p,sd),(0,9))
    b=torch.lerp(old,pop.repeat_interleave(k,dim=0),focus(p))
    b[:k]=old[:k]
    # 逐帧核验高位平移、对准和下降，避免只按掉进盒子选模型。
    path=[]
    original=e.transport.step
    def trace(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity):
        result=original(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity)
        held=contact & e.transport.lifted & ~e.transport.released
        path.append(torch.cat([offset[:,:2],(offset[:,2]-extent[:,2]-floor)[:,None],
                   velocity[:,:3],held[:,None],e.transport.released[:,None],g.placed[:,None]],1))
        return result
    e.transport.step=trace
    r=episode(m,e,g,x,a,b)
    ordered=stages(torch.stack(path))
    counts=torch.cat([r,ordered[:,4:6]],1).reshape(n,k,-1).sum(1)
    idx=(counts[:,2]+.15*counts[:,4]+.45*counts[:,5]+.22*counts[:,6]).argmax()
    print('WINNER',int(idx),counts.int().tolist(),flush=True)
    if int(idx)>0: sd['grip']=pop[idx].clone()
    torch.save(data,out/'actor_smooth.pt')
if __name__=='__main__':
    try:check()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:app.close()
