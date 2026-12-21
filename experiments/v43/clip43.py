"""每种观测限幅都保留 91 维状态，不依赖执行阶段或目标所在象限。"""
def clip(x,m,mode):
    indices=[49,75,78,81,84]
    if mode=='raw': return x
    limit=float(mode[1:])
    if mode[0]=='a':
        return ((x-m.center)/m.spread).clamp(-limit,limit)*m.spread+m.center
    if mode[0]=='p': indices=[48,49,50]+list(range(74,86))
    if mode[0]=='b': indices+=[87]
    # 只限制离群的相对坐标，不截断其它物理量。
    x[:,indices]=x[:,indices].clamp(m.center[indices]-limit*m.spread[indices],m.center[indices]+limit*m.spread[indices])
    return x
