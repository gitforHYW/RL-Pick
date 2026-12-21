"""独立的整段轨迹验收。长度单位为米，控制频率为 30 Hz。"""
import torch
def stages(path):
    p=path[:,:,:2]
    h=path[:,:,2]
    d=p.norm(dim=2)
    speed=path[:,:,3:5].norm(dim=2)
    held=path[:,:,6].bool()
    win=path[:,:,8].bool().any(0)
    t=torch.arange(len(path),device=h.device)[:,None]
    idx=torch.arange(h.shape[1],device=h.device)
    last=(held*t).amax(0)
    high=held&(h>=.075)
    raised=high&(d>=.23)
    # 从第一次远处抬到 75 mm 到首次对准，携带跨越至少 18 cm，全程高度不低于 70 mm。
    lift=raised.int().argmax(0)
    align=high&(d<=.05)&(speed<=.2)
    first=align.int().argmax(0)
    transit=(t>=lift)&(t<=first)
    low=h.masked_fill(~transit,1).amin(0)
    peak=h.masked_fill(~transit,-1).amax(0)
    carried=raised.any(0)&align.any(0)&(first>lift)&(low>=.07)&(peak-low<=.045)
    # 从对准起到最后有效对捏为止，检查整个区间，而不只比较起点与终点。
    after=(t>=first)&(t<=last)
    drift=(p-p[first,idx]).norm(dim=-1).masked_fill(~after,0.).amax(0)
    down=h[first,idx]-h[last,idx]
    v=path[last,idx,3:6].norm(dim=1)
    ordered=carried&(drift<=.025)&(down>=.04)&(h[last,idx]<=.035)&win
    gentle=ordered&(v<=.20)
    return torch.stack([win,raised.any(0),align.any(0),carried,ordered,gentle,h[first,idx],drift,down,h[last,idx],v,d[last,idx],low,peak],1)
