"""用固定验证集挑选一个权重，然后对新位置和新角度做首次尝试配对复测。"""
import csv,os
from common43 import *
from clip43 import clip

def choose():
    scores=[]
    for path in out.glob('val_*.pt'):
        it=int(path.stem.split('_')[1])
        if not it: continue
        w,_,_,ev=torch.load(path,weights_only=True)
        rates=[ev[w==mm,4].float().mean().item() for mm in (30,50,60,80)]
        # 中心区至少 92/96，兼顾各档并优先扩大 ±8 cm 表现。
        mark=sum(a*b for a,b in zip(rates,[.10,.15,.20,.55]))
        scores.append((rates[0]>=.9583,mark,rates[-1],it))
    print('CHOSEN',max(scores),flush=True)
    return max(scores)[-1]

@torch.no_grad()
def evaluate():
    it=choose()
    seed=int(os.environ['SEED'])
    n=1536
    m=init(n*3)
    new=run.Student().cuda().eval()
    new.load_state_dict(torch.load(out/f'flat_{it}.pt',map_location='cpu',weights_only=True))
    for key in ('center','spread','scale'): assert torch.equal(getattr(m,key),getattr(new,key))
    w,x,a=positions(seed,[192,256,256,832])
    def transform(o,p):
        z=inputs(o,p,'flat')
        # 第一个分组使用原 V42，第二组只改输入限幅，第三组加载续训后的模型。
        return torch.cat([z[:n],clip(z[n:],m,'a3')])
    run.features=transform
    pose(a.repeat(3))
    _,events=run.rollout([m,m,new],x.repeat(3,1),torch.zeros(732,3*n,15,device='cuda'))
    with (out/f'test_{seed}.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['model','sample','width','x','y','angle',*run.keys])
        for name,ev in zip(['V42','limit',f'flat_{it}'],events.chunk(3)):
            for i,row in enumerate(torch.cat([w[:,None],x,a[:,None],ev],1).cpu().tolist()):
                writer.writerow([name,i,int(row[0]),*row[1:4],*map(int,row[4:])])
            print('TEST',name,[ev[w==mm].sum(0).tolist() for mm in (30,50,60,80)],flush=True)

if __name__=='__main__':
    try: evaluate()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
