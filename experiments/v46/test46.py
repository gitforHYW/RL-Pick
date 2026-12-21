"""从标准开始姿态独立测评，每个初始位置只取第一次，不使用快照。"""
from ordered import *
@torch.no_grad()
def evaluate():
    ids=os.environ['IDS'].split(',')
    seed=int(os.environ.get('SEED','46801'))
    n=int(os.environ.get('N','256'))
    size=len(ids)*n
    m,raw=setup(size)
    meter=PathMeter(raw)
    models=[]
    for k in ids:
        f=out/f'flat_{k}.pt'
        if k=='43old': f=Path('logs/v43/flat_188.pt')
        if k=='45old': f=Path('logs/v45/flat_212.pt')
        b=run.Student().cuda().eval()
        b.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'))
        models.append(b)
    _,x,a=positions(seed,[n,0,0,0])
    pose(a.repeat(len(ids)))
    horizon=int(os.environ.get('T','410'))
    d,e=run.rollout(models,x.repeat(len(ids),1),torch.zeros(horizon,size,15,device='cuda'),horizon)
    path=torch.stack(meter.path)
    # 只保留回合有效部分，以免成功后的动作被计入。
    path[:,:,6:9]*=d[:,:,-1:]
    r=metrics(path)
    for k,v in zip(ids,r.chunk(len(ids))):log(k,v)
    torch.save((ids,path.cpu(),x.cpu(),a.cpu(),e.cpu()),out/f'eval_{seed}.pt')
if __name__=='__main__':
    try: evaluate()
    finally: app.close()
