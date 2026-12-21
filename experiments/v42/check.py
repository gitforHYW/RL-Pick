"""每次验证后按实际角度分段检查，避免只看总体均值。"""
from pathlib import Path
import torch
p=Path('logs/v42')
for path in sorted(p.glob('validation_*.pt'),key=lambda f:int(f.stem.split('_')[-1])):
    xy,a,e,r=torch.load(path,weights_only=True)
    masks=[(a>i)&(a<=i+15)&(a!=0) for i in range(-45,45,15)]
    for mode,t in zip(['flat','wave'],e.chunk(2)):
        print(path.stem,mode,t[a!=0].sum(0).tolist(),[round(float(t[k,4].float().mean()*100),1) for k in masks])
