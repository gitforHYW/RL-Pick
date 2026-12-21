"""第二轮反向课程。提高对低速松手的偏好，真实物理反馈决定每次更新。"""
from search import *
def utility(v,z):
    h,err,vel,_,down,_,seen=z.T
    # 同时满足低高度、慢速和真实持握下降。平滑项使尚未过线的动作也可比较。
    p=torch.sigmoid((.030-h)/.007)*torch.sigmoid((.175-vel)/.055)*torch.sigmoid((down-.021)/.005)
    return v*seen*(.48+.16*terminal_score(z)+.72*p+.18*gentle(z)+.09*(1-err/.10).clamp(0,1))

def main():
    torch.manual_seed(45902)
    m,meter=setup(1024)
    m.requires_grad_(False)
    x,a,bank,_,_=torch.load(out/'bank.pt',weights_only=True,map_location='cuda')
    _,_,center,proj=torch.load(out/'check_24.pt',weights_only=True,map_location='cuda')
    for it in range(25,57):
        t=255 if it<=39 else 230 if it<=46 else 195 if it<=52 else 0
        scale=torch.tensor([.105,.14,.075]+[.019]*3+[.085]*9,device='cuda')
        scale*=.8**((it-25)//6)
        # 64 个参数样本，每个样本分配 16 个随机快照，降低偶然一次成功的影响。
        eps=torch.randn(32,4,15,device='cuda')
        w=center+torch.cat((eps,-eps))*scale
        w[0]=center
        ids=torch.randperm(len(x),device='cuda')%64
        v,z=rollout(m,meter,x,bank[t],t,w[ids],proj)
        reward=utility(v,z)
        r=torch.zeros(64,device='cuda').scatter_add_(0,ids,reward)/16
        best=r.topk(6).indices
        center=.12*center+.88*(w[best]*torch.softmax(r[best]*10,0)[:,None,None]).sum(0)
        print('ROUND',it,t,round(float(r.mean()),3),round(float(r.max()),3),int((v&gentle(z)).sum()),flush=True)
        save(m,center,proj,it)
        if it in (28,32,36,39,43,46,49,52,54,56):
            v,z=rollout(m,meter,x,bank[t],t,center.expand(len(x),-1,-1),proj)
            log(f'VAL {it}',v,z)
            torch.save((v.cpu(),z.cpu(),center.cpu(),proj.cpu()),out/f'check_{it}.pt')
if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
