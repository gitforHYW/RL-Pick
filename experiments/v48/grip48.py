"""对易失败偏航重新探索，评价每一组参数的完整回合。"""
from fit import *

@torch.no_grad()
def train():
    n,k=48,32
    m,e,g=model(n*k)
    sd=torch.load(out/'actor_final.pt',map_location='cuda',weights_only=True)['context']
    torch.manual_seed(48581)
    mu=torch.tensor([0.,0.,0.,0.,-.10]+[0.]*9,device='cuda')
    std=mu.new_tensor([.085,.12,.004,.004,.055]+[.09]*9)
    best=mu.clone()
    for i in range(11):
        x=(torch.rand(k,2,device='cuda')*.06-.03).repeat(n,1)
        a=(20.5+6.5*torch.rand(k,device='cuda')+90*torch.randint(-2,2,(k,),device='cuda')).repeat(n)
        p=coordinates(x,a)
        pop=mu+torch.randn(n,14,device='cuda')*std
        pop[0]=0
        pop[1]=best
        pop[2]=mu
        if i==0:
            pop[3:17]=0
            pop[3:17,4]=torch.linspace(-.04,-.30,14,device='cuda')
            pop[17:35]=mu
            pop[17:35,5:]+=torch.eye(9,device='cuda').repeat(2,1)*torch.tensor([.18,-.18],device='cuda').repeat_interleave(9)[:,None]
        old=torch.nn.functional.pad(predict(p,sd),(0,9))
        b=torch.lerp(old,pop.repeat_interleave(k,dim=0),focus(p))
        b[:k]=old[:k]
        r=episode(m,e,g,x,a,b)
        scores=reward(r).reshape(n,k).mean(1)
        counts=r.reshape(n,k,-1).sum(1)
        scores[0]=-1
        elite=pop[scores.topk(7).indices]
        mu.lerp_(elite.mean(0),.85)
        std.lerp_(elite.std(0),.4)
        std=std.minimum(mu.new_tensor([.12,.13,.005,.005,.065]+[.115]*9))
        best=elite[0].clone()
        print('GRIP',i,counts[[0,1,2,int(scores.argmax())]].int().tolist(),best[:5].tolist(),flush=True)
        torch.save((pop,counts,mu,best),out/f'grip{i}.pt')
if __name__=='__main__':
    try:train()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:app.close()
