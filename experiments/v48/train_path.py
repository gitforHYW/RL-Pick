"""对易失败偏航重新探索，评价每一组参数的完整回合。"""
from fit import *
from strict import stages

@torch.no_grad()
def train():
    n,k=48,32
    m,e,g=model(n*k)
    sd=torch.load(out/'actor_final.pt',map_location='cuda',weights_only=True)['context']
    torch.manual_seed(48681)
    mu=torch.tensor([0.,0.,0.,0.,-.012]+[0.]*9,device='cuda')
    std=mu.new_tensor([.085,.12,.004,.004,.018]+[.035]*9)
    best=mu.clone()
    path=[]
    original=e.transport.step
    def trace(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity):
        result=original(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity)
        held=contact & e.transport.lifted & ~e.transport.released
        path.append(torch.cat([offset[:,:2],(offset[:,2]-extent[:,2]-floor)[:,None],
                   velocity[:,:3],held[:,None],e.transport.released[:,None],g.placed[:,None]],1))
        return result
    e.transport.step=trace
    for i in range(10):
        path.clear()
        x=(torch.rand(k,2,device='cuda')*.06-.03).repeat(n,1)
        a=(20.5+6.5*torch.rand(k,device='cuda')+90*torch.randint(-2,2,(k,),device='cuda')).repeat(n)
        p=coordinates(x,a)
        pop=mu+torch.randn(n,14,device='cuda')*std
        pop[0]=0
        pop[1]=best
        pop[2]=mu
        old=torch.nn.functional.pad(predict(p,sd),(0,9))
        b=torch.lerp(old,pop.repeat_interleave(k,dim=0),focus(p))
        b[:k]=old[:k]
        r=episode(m,e,g,x,a,b)
        o=stages(torch.stack(path))
        scores=(reward(r)+.52*o[:,4]+.24*o[:,5]).reshape(n,k).mean(1)
        r=torch.cat([r,o[:,4:6]],1)
        counts=r.reshape(n,k,-1).sum(1)
        scores[0]=-1
        elite=pop[scores.topk(7).indices]
        mu.lerp_(elite.mean(0),.85)
        std.lerp_(elite.std(0),.4)
        std=std.minimum(mu.new_tensor([.12,.13,.005,.005,.065]+[.115]*9))
        best=elite[0].clone()
        print('GRIP',i,counts[[0,1,2,int(scores.argmax())]].int().tolist(),best[:5].tolist(),flush=True)
        torch.save((pop,counts,mu,best),out/f'ordered{i}.pt')
if __name__=='__main__':
    try:train()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:app.close()
