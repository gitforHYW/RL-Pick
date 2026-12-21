"""短程微调单 Actor，保留原始控制、观测、完整抓取和抬升过程。"""
from measure import *
from reward import terminal_score,quality,gentle
from long import restore,update
import os

def train():
    n=512
    torch.manual_seed(44029)
    m,meter=setup(n)
    c,vo,_=restore()
    state=torch.load('logs/v43/training_188.pt',map_location='cpu',weights_only=True)
    c.load_state_dict(state['critic'])
    vo.load_state_dict(state['value_opt'])
    opt=torch.optim.Adam(m.parameters(),lr=9e-6,fused=True)
    # 新目标用新的策略优化器动量，Critic 先用原策略的实际放置质量校准。
    _,vx,va=positions(44100,[n,0,0,0])
    for it in range(21):
        if it:
            _,xy,a=positions(44500+it,[n,0,0,0])
            pose(a)
            meter.reset()
            noise=torch.randn(360,n,15,device='cuda')*run.sigma
            d,events=run.rollout([m],xy,noise,360)
            z=meter.read(d)
            # 第110列是首次稳定放置事件。先用质量分加权，再由 V41 PPO 计算 MC 回报。
            d[:,:,110]*=terminal_score(z)
            # 只对抬升后动作计算梯度；仍然是一个共享网络，验证会复查完整回合。
            d[:,:,-1]*=d[:,:,107].cumsum(0).clamp_max(1)
            if it==1:
                from optimize import fit,targets
                valid=d[:,:,-1].bool()
                fit(c,vo,d[:,:,:91][valid],targets(d)[1][valid],350)
            count,kl=update(m,c,opt,vo,d,noise,.025,.2)
            print('TRAIN',it,count,kl,opt.param_groups[0]['lr'],int(events[:,4].sum()),flush=True)
        if it%5==0:
            pose(va)
            meter.reset()
            data,v=run.rollout([m],vx,torch.zeros(400,n,15,device='cuda'),400)
            z=meter.read(data)
            valid=v[:,4]
            print('VALID',it,int(valid.sum()),int((gentle(z)&valid).sum()),float((terminal_score(z)*valid).mean()),z[valid,:5].median(0).values.tolist(),flush=True)
            torch.save((v.cpu(),z.cpu()),out/f'val_{it}.pt')
            torch.save(m.state_dict(),out/f'flat_{it}.pt')
            torch.save(dict(critic=c.state_dict(),opt=opt.state_dict(),value_opt=vo.state_dict(),iteration=it),out/f'training_{it}.pt')
if __name__=='__main__':
    try: train()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally: app.close()
