"""对候选做同起点、同角度的配对筛选。"""
from fit import *
@torch.no_grad()
def check():
    n,k=10,192
    m,e,g=model(n*k)
    data=torch.load(out/'actor_final.pt',map_location='cuda',weights_only=True)
    sd=data['context']
    torch.manual_seed(48607)
    x=(torch.rand(k,2,device='cuda')*.06-.03).repeat(n,1)
    a=(18+11*torch.rand(k,device='cuda')+90*torch.randint(-2,2,(k,),device='cuda')).repeat(n)
    p=coordinates(x,a)
    pop=[torch.load(out/f'grip{i}.pt',map_location='cuda',weights_only=True)[-1] for i in range(3,11)]
    pop=torch.stack([pop[0]*0]+pop+[torch.stack(pop[3:]).mean(0)])
    old=torch.nn.functional.pad(predict(p,sd),(0,9))
    b=torch.lerp(old,pop.repeat_interleave(k,dim=0),focus(p))
    b[:k]=old[:k]
    r=episode(m,e,g,x,a,b)
    counts=r.reshape(n,k,-1).sum(1)
    idx=(counts[:,2]+.25*counts[:,4]+.20*counts[:,3]).argmax()
    print('WINNER',int(idx),counts.int().tolist(),flush=True)
    if int(idx)>0: sd['grip']=pop[idx].clone()
    torch.save(data,out/'actor_48.pt')
if __name__=='__main__':
    try:check()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:app.close()
