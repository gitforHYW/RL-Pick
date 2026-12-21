"""收紧下降和减速的评分，并回到标准起点检验。"""
from spatial import *
from strict import stages
@torch.no_grad()
def train():
    torch.manual_seed(46271)
    m,meter=make(1024)
    x,a,bank,*_=torch.load('logs/v45/bank.pt',weights_only=True,map_location='cuda')
    m.load_state_dict(torch.load(out/'actor_41.pt',weights_only=True,map_location='cpu'))
    center=m.spatial.clone()
    for it in range(42,62):
        t=255 if it<51 else 230 if it<56 else 195 if it<59 else 0
        scale=torch.tensor([.040,.040,.018,.07,.038]+[.003]*3+[.02]*9,device='cuda')
        eps=torch.randn(32,len(center),17,device='cuda')*scale
        w=center+torch.cat([eps,-eps])*.84**((it-42)//5)
        w[0]=center
        ids=torch.randperm(len(x),device='cuda')%64
        r,path=simulate(m,meter,x,bank,t,w[ids],365-t)
        # 短回合沿用有序下降指标，完整回合额外检查高位搬运的全程。
        bonus=stages(path)[:,4] if t<=195 else r[:,3]
        score=r[:,0]*.5+.55*bonus+.48*r[:,4]+r[:,1]*( .28*torch.sigmoid((.18-r[:,7])/.035)+.15*torch.exp(-(r[:,8]/.02)**2)+.14*torch.exp(-(r[:,10]/.05)**2))
        values=torch.zeros(64,device='cuda').scatter_add_(0,ids,score)/16
        best=values.topk(8).indices
        center=.22*center+.78*(w[best]*torch.softmax(values[best]*5,0)[:,None,None]).sum(0)
        m.spatial.copy_(center)
        print('TRAIN',it,t,r[:,1:5].sum(0).int().tolist(),flush=True)
        torch.save(m.state_dict(),out/f'actor_{it}.pt')
        if it in (46,50,55,58,61):
            r,path=simulate(m,meter,x,bank,t,center,365-t)
            log(f'VAL {it}',r)
            torch.save((r.cpu(),path.cpu()),out/f'trace_{it}.pt')
if __name__=='__main__':
    try:train()
    finally:app.close()
