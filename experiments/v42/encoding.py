"""对称方块的观测编码，部署和训练共用。不会改变物理姿态或发出动作。"""
import torch
from student import features

def inputs(obs,xy,mode):
    x=features(obs,xy)
    if mode=='raw':
        return x
    # 隐去四元数时使用正放方块的单位四元数作为原网络输入基准。
    w,i,j,k=x[:,51:55].unbind(1)
    if mode=='flat':
        x[:,51:55]=x.new_tensor([1.,0.,0.,0.])
    elif mode=='wave':
        # 4 倍角编码使相差 90 度的方块具有同样的特征，±45 度交界也连续。
        # 仅对平放时的 yaw 泛化，倾斜时取绕竖轴的扭转分量。
        phase=8*torch.atan2(k,w)
        x[:,51:55]=torch.stack([1+.02*(phase.cos()-1),i*0,j*0,.03*phase.sin()],1)
    else:
        raise ValueError(mode)
    return x
