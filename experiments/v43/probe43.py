"""比较远距离相对位置输入限幅对负 Y 侧策略行为的影响。只测观测，不改动作。"""
from common43 import *

def main():
    torch.manual_seed(431)
    k=320
    modes=['raw','pad','delta','bin','both','all','normal','normal4','normal3','norm25']
    n=k*len(modes)
    m=init(n)
    x=torch.rand(k,2,device='cuda')*.12-.06
    x[:,1]=torch.rand(k,device='cuda')*.038-.08
    pose((torch.rand(k,device='cuda')*360-180).repeat(len(modes)))
    pad=[75,78,81,84]
    # 根据标准起点的负 3 cm 样本估算各输入的典型范围。
    def obs(o,xy):
        f=inputs(o,xy,'flat')
        for v,mode in zip(f.chunk(len(modes)),modes):
            if mode in ('pad','both','all'): v[:,pad]=v[:,pad].clamp(max=1.6)
            if mode in ('delta','both','all'): v[:,49].clamp_(min=-.60)
            if mode in ('bin','all'): v[:,87].clamp_(max=1.1)
            if mode.startswith('norm'):
                limit=dict(normal=5.,normal4=4.,normal3=3.,norm25=2.5)[mode]
                v.copy_(((v-m.center)/m.spread).clamp(-limit,limit)*m.spread+m.center)
        return f
    run.features=obs
    d,e=run.rollout([m],x.repeat(len(modes),1),torch.zeros(370,n,15,device='cuda'),370)
    print('first',d[0,0,[49,75,78,81,84,87,90]],flush=True)
    for i,(mode,v) in enumerate(zip(modes,e.chunk(len(modes)))):
        print('MODE',mode,d[:30,i*k:(i+1)*k,92].tanh().mean().item(),v.sum(0).tolist(),v[x[:,1]<-.06].sum(0).tolist(),flush=True)
if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
    finally: app.close()
