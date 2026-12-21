"""在保留验证集上选择角度特征参数。"""
from fit import *

@torch.no_grad()
def select():
    k=256
    m,e,g=model(k*8)
    x,a=samples(4*k,48512)
    x,a=x[:k].repeat(8,1),a[:k].repeat(8)
    p=coordinates(x,a)
    z= torch.load(out/'yaw4.pt',weights_only=True,map_location='cuda')[-1]
    y= torch.load(out/'yaw6.pt',weights_only=True,map_location='cuda')[-1]
    pop=torch.stack([z*0,z,z*1.35,z*.75,y,(z+y)/2,z.new_tensor([-.15,-.12,0,0,0]),z*1.7])
    r=episode(m,e,g,x,a,pop.repeat_interleave(k,dim=0)*strength(p)).reshape(8,k,-1)
    counts=r.sum(1)
    idx=(counts[:,2]+.15*counts[:,4]).argmax()
    print('SELECT',int(idx),counts.int().tolist(),flush=True)
    torch.save((pop,counts,pop[idx]),out/'selected.pt')
if __name__=='__main__':
    try:select()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:app.close()
