"""在单策略内用小型径向基网络学习起点、方块偏航与抓取动作的关系。"""
import torch

def coordinates(x,a):
    # 方块平放，旋转 90 度等价。角度单位为度，位置单位为米。
    return torch.cat([x,((a+45)%90-45)[:,None]],1)

def kernel(p,q):
    # 两个位置靠近、角度相似的试验共享信息。位置外缘另设不依赖角度的平滑项。
    dx,dy,da=(p[:,None]-q[None]).unbind(2)
    spatial=torch.exp(-.5*((dx/.023)**2+(dy/.009)**2))
    angular=torch.exp(-.5*(((da+45)%90-45)/4.5)**2)
    return spatial*(.12+angular)

def strength(p):
    # 中心区已学好的角度不扰动。只决定微调幅度，不规定动作方向。
    yaw=torch.exp(-.5*((p[:,2]-23.5)/5.)**2)
    edge=((p[:,:2].abs().amax(1)-.035)/.025).clamp(0,1)
    return torch.maximum(yaw,edge)[:,None]

def predict(p,sd):
    w=kernel(p,sd['centers'])
    c=(w@sd['coef'])/w.sum(1,keepdim=True).clamp_min(1e-6)
    if 'yaw' in sd:
        # 基函数在位置上连续过渡，共用一个策略和同一套输出。
        radial=((p[:,:2].abs().amax(1,keepdim=True)-.030)/.022).clamp(0,1)
        c=torch.lerp(sd['yaw'],c,radial)
    b=strength(p)*c
    if 'grip' in sd:
        # 只在初始偏航特征最显著且靠近中心时，增加手指与腕部的输出自由度。
        b=torch.nn.functional.pad(b,(0,9))
        return torch.lerp(b,sd['grip'],focus(p))
    return b

def focus(p):
    radial=((.05-p[:,:2].abs().amax(1,keepdim=True))/.02).clamp(0,1)
    return radial*torch.exp(-.5*((p[:,2:3]-23.8)/3.6)**2)

def act(m,f,state,bias,lifted):
    # 通过输入层末两列调整上下文。额外输出只影响抬起前的平面平移与腕部旋转。
    f[:,-2:]+=bias[:,:2]*m.spread[-2:]
    u=m(f,state)
    d=bias[:,2:]*(~lifted)[:,None]
    u[:,:2]+=d[:,:2]
    u[:,5]+=d[:,2]
    if bias.shape[1]>5:
        u[:,6:]+=d[:,3:]
    return u.clamp_(-1,1)
