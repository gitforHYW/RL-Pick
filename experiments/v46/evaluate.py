"""各模型从同一组 home 场景出发。整回合直接执行各自 Actor，无脚本辅助或快照。"""
from spatial import *
from strict import stages
@torch.no_grad()
def test():
    ids=os.environ['IDS'].split(',')
    seed=int(os.environ['SEED'])
    n=int(os.environ['N'])
    size=len(ids)*n
    old,meter=setup(size)
    meter=PathMeter(meter)
    models=[]
    for label in ids:
        if label=='V43':
            models.append(old)
            continue
        if label=='V45':
            net=run.Student()
            f=Path('logs/v45/flat_212.pt')
        else:
            net=SpatialActor()
            f=out/f'actor_{label}.pt'
        net.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'))
        models.append(net.cuda().eval())
    count=[n,0,0,0] if not os.environ.get('WIDE') else [n//2,n//4,0,n//4]
    width,x,a=positions(seed,count)
    e=run.env
    pose(a.repeat(len(ids)))
    e.starts[2][0,:,:2]=run.origin+x.repeat(len(ids),1)
    alive=torch.ones_like(e.lifted)
    e.reset_done(alive)
    obs=e.initial_obs.clone()
    meter.clear()
    for i in range(int(os.environ.get('T','732'))):
        f=run.features(obs,x.repeat(len(ids),1))
        actions=torch.cat([m(fi) for m,fi in zip(models,f.chunk(len(ids)))])
        obs,_,term,timeout,info=e.step(actions)
        meter.path[-1][:,6:]*=alive[:,None]
        alive=alive&~(term|timeout)
        if not alive.any():break
    path=torch.stack(meter.path)
    results=stages(path)
    for label,s in zip(ids,results.chunk(len(ids))):
        for w in width.unique():
            r=s[width==w]
            print('TEST',label,int(w),len(r),r[:,:6].sum(0).int().tolist(),flush=True)
    torch.save((ids,width.cpu(),x.cpu(),a.cpu(),path.cpu(),results.cpu()),out/f'result_{seed}.pt')
if __name__=='__main__':
    try:test()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:app.close()
