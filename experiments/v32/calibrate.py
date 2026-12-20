"""只用偶数编号的成功轨迹，把接触反力转回指端局部坐标，估计有效施力方向。"""
import torch
from torch.nn.functional import normalize
from rlpick.envs.opposition import pad_directions
d=torch.load("logs/orientation/physics.pt",weights_only=True)
chosen=d["ok"].any(0) & (torch.arange(d["ok"].shape[1])%2==0)
q=d["q"][29,chosen].clone()
q[...,:3]*=-1  # 单位四元数取共轭表示逆旋转
forces=d["force"][29,chosen]
local=pad_directions(q,-normalize(forces,dim=-1))
print('标定数量',int(chosen.sum()),'食指、拇指方向均值',local.mean(0)[:2])
