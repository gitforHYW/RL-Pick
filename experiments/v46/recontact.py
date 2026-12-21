"""只读诊断。记录松手后的手指与方块受力、方块水平位移和掌心高度。"""
from spatial import *
@torch.no_grad()
def check():
    n=256
    _,meter=setup(2*n)
    e=run.env
    _,x,a=positions(460793,[n,0,0,0])
    pose(a.repeat(2))
    e.starts[2][0,:,:2]=run.origin+x.repeat(2,1)
    alive=torch.ones_like(e.lifted)
    e.reset_done(alive)
    obs=e.initial_obs.clone()
    models=[]
    for i in [46,58]:
        m=SpatialActor().cuda().eval()
        m.load_state_dict(torch.load(out/f'actor_{i}.pt',map_location='cpu',weights_only=True))
        models.append(m)
    old=e.transport.step
    history=[]
    def log_step(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity):
        win=old(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity)
        hand=e.robot.get_link_transforms()[:,e.palm,:3]-e.origins
        history.append(torch.cat([offset[:,:2],(offset[:,2]-extent[:,2]-floor)[:,None],
                    e.transport.released[:,None],force,hand,win[:,None],alive[:,None]],1))
        return win
    e.transport.step=log_step
    for i in range(440):
        f=run.features(obs,x.repeat(2,1))
        acts=torch.cat([m(z) for m,z in zip(models,f.chunk(2))])
        obs,_,term,timeout,info=e.step(acts)
        alive=alive&~(term|timeout)
        if not alive.any():break
    torch.save(torch.stack(history).cpu(),out/'recontact.pt')
if __name__=='__main__':
    try:check()
    finally:app.close()
