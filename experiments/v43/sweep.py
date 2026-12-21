from common43 import *
from clip43 import clip
def main():
    modes=['raw','a3','p3','y3','y2.8','y2.6','y2.4','y2.2','y2','b2.8','p2.6','p2.2']
    k=320
    n=len(modes)*k
    m=init(n)
    _,x,a=positions(43417,[80,80,0,160])
    x[-160:,1]=torch.rand(160,device='cuda',generator=torch.Generator(device='cuda').manual_seed(4351))*.032-.08
    run.features=lambda o,xy:torch.cat([clip(z.clone(),m,s) for z,s in zip(inputs(o,xy,'flat').chunk(len(modes)),modes)])
    pose(a.repeat(len(modes)))
    d,e=run.rollout([m],x.repeat(len(modes),1),torch.zeros(380,n,15,device='cuda'),380)
    for s,v in zip(modes,e.chunk(len(modes))):
        print('MODE',s,[r.sum(0).tolist() for r in v.split([80,80,160])],flush=True)
if __name__=='__main__':
    try: main()
    finally: app.close()
