"""同一组未见起点，正常复位并执行完整抓取、放置、撤离。"""
from search import *
from context48 import *
from strict import stages

@torch.no_grad()
def test(labels):
    n=3072
    m,e,meter=model(n)
    width,x,a=positions(49036 if 'smooth' in labels else 49016 if '48' in labels else 48996,[1024,512,0,1536])
    # 额外的 512 个角度专项独立计数，不混入均匀随机的整体成绩。
    ids=(width==30).nonzero().flatten()[:512]
    width[ids]=15
    rng=torch.Generator().manual_seed(49037 if 'smooth' in labels else 49017 if '48' in labels else 48997)
    a[ids]=(15+15*torch.rand(512,generator=rng)+90*torch.randint(-2,2,(512,),generator=rng)).cuda()
    pose(a)
    e.starts[2][0,:,:2]=run.origin+x
    original=e.transport.step
    def trace(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity):
        result=original(rewards,passed,contact,cube,base,h,offset,extent,half_xy,rim,floor,force,velocity)
        held=contact & e.transport.lifted & ~e.transport.released
        path.append(torch.cat([offset[:,:2],(offset[:,2]-extent[:,2]-floor)[:,None],
                   velocity[:,:3],held[:,None],e.transport.released[:,None],meter.placed[:,None]],1))
        return result
    e.transport.step=trace
    for label in labels:
        bias=x.new_zeros(n,5)
        if label!='base':
            sd=torch.load(out/f'actor_{label}.pt',map_location='cuda',weights_only=True)
            m.load_state_dict(sd['actor'])
            bias=predict(coordinates(x,a),sd['context'])
        e.reset_done(torch.ones_like(e.lifted))
        meter.reset_all()
        obs=e.initial_obs.clone()
        path,stats,end=[],[],[]
        for t in range(480):
            obs,_,term,timeout,_=e.step(act(m,run.features(obs,x),meter.state(),bias,e.transport.lifted))
            stats.append(torch.cat([meter.record(),meter.age[:,None],meter.delta],1))
            end.append(term|timeout|(meter.age>=60))
        # 对各行独立截断，保留首次结束之前的轨迹，防止失败后又被算作成功。
        end[-1].fill_(True)
        last=torch.stack(end).int().argmax(0)
        valid=torch.arange(len(path),device=x.device)[:,None]<=last
        traj=torch.stack(path)*valid[:,:,None]
        seq=torch.stack(stats)
        r=seq[last,torch.arange(n,device=x.device)]
        ordered=stages(traj)
        hit=seq[:,:,7].diff(dim=0)>0
        late=(hit & (seq[1:,:,10]>=4) & valid[1:]).any(0)
        clean=(r[:,10]>=60)&(r[:,8]>=6)&(r[:,2]==0)&(r[:,3]<=.010)&(r[:,6]<.06)
        torch.save((width,x,a,ordered,r,late,clean,last,seq,traj),out/f'test_{label}_path.pt' if 'smooth' in labels else out/f'test_{label}_paired.pt' if '48' in labels else out/f'test_{label}.pt')
        for mm in [15,30,50,80,100]:
            sel=(width==80)&(x.abs().amax(1)>.05) if mm==100 else width==mm
            ok=sel&r[:,1].bool()
            print('TEST',label,mm,'N place ordered gentle rel hit late clear strict ordered_clean',
              [int(z[sel].sum()) for z in [sel,r[:,0],ordered[:,4],ordered[:,5],r[:,1],r[:,2],late,r[:,8]>=6,clean,clean&ordered[:,4].bool()]],
              'med mm', [round(float(v)*1000,1) for v in r[ok,3:7].median(0).values],flush=True)
if __name__=='__main__':
    try:test(sys.argv[1:] or ['base','best'])
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:app.close()
