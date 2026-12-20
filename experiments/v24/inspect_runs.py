"""从实际接触力、净空和位移判断动作发生了什么。"""
import torch
from rlpick.envs.curriculum import opposing_contact

def inspect(d):
    f=d['forces']
    contact=opposing_contact(f.flatten(0,1).norm(dim=2),f.flatten(0,1)).reshape(f.shape[:2]) & (d['table']<5)
    hold=torch.zeros_like(contact,dtype=torch.long)
    for t in range(len(hold)):
        hold[t]=(hold[t-1]+1)*contact[t]
    displacement=(d['cube']-d['base'])[:,:,:2].norm(dim=2)*1000
    return dict(contact=hold.amax(0), max_height=d['h'].amax(0)*1000,
                verified=d['height'].sum(0)*12.5, done=d['lift_bonus'].amax(0)>0,
                table=d['table'].amax(0), hit=f.norm(dim=3).amax((0,2)),
                displacement=displacement.amax(0), end=d['h'][-1]*1000,
                lost=(d['h'][-1]<.005)&(d['height'].sum(0)>1.6))
if __name__=='__main__':
    d=torch.load("logs/audit24/physics.pt",weights_only=True)
    print(d['init'][::270], d['ref'][0],d['base'][0],d['init_pads'][0]-d['base'][0])
    stats=inspect(d)
    print('case: max hold, max height, verified, successes, peak table, peak finger, max push, end height, lost')
    for i,name in enumerate(d['names']):
        row=[v[i*9:i*9+9] for v in stats.values()]
        print('/'.join(name),*[round(float(x.sum() if x.dtype==torch.bool else x.max()),2) for x in row])
