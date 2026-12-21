"""在最敏感的角度区间用共同随机数挑选连续角度特征的参数。"""
from fit import *

@torch.no_grad()
def angle():
    n,k=32,48
    m,e,g=model(n*k)
    torch.manual_seed(48333)
    mu=torch.tensor([-.06,-.1,0.,0.,0.],device='cuda')
    std=mu.new_tensor([.145,.175,.006,.006,.046])
    best=mu.clone()
    for i in range(8):
        # 每轮所有候选尝试同一组 48 对位置和角度，不同轮重新采样。
        x=(torch.rand(k,2,device='cuda')*.06-.03).repeat(n,1)
        a=(19+10*torch.rand(k,device='cuda')+90*torch.randint(-2,2,(k,),device='cuda')).repeat(n)
        pop=mu+torch.randn(n,5,device='cuda')*std
        pop[0]=0
        pop[1]=best
        pop[2]=mu
        if i==0:
            pop[3:12]=0
            pop[3:12,4]=torch.linspace(-.11,.11,9,device='cuda')
            pop[12:21]=0
            pop[12:21,:2]=torch.cartesian_prod(mu.new_tensor([-.15,0,.15]),mu.new_tensor([-.24,-.12,0.]))
        r=episode(m,e,g,x,a,pop.repeat_interleave(k,dim=0)*strength(coordinates(x,a)))
        scores=reward(r).reshape(n,k).mean(1)
        counts=r.reshape(n,k,-1).sum(1)
        elite=pop[scores.topk(6).indices]
        mu.lerp_(elite.mean(0),.8)
        std.lerp_(elite.std(0),.45)
        best=elite[0].clone()
        print('ANGLE',i,'base/previous/mean/best',counts[[0,1,2,int(scores.argmax())]].int().tolist(),best.tolist(),flush=True)
        torch.save((pop,counts,mu,best),out/f'yaw{i}.pt')
if __name__=='__main__':
    try:angle()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:app.close()
