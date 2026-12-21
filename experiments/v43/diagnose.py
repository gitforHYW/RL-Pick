"""读取固定验证集分段表现，按外圈与方向诊断丢分原因。"""
import torch
from pathlib import Path
for path in sorted(Path('logs/v43').glob('val_*.pt'),key=lambda p:int(p.stem[4:]))[-3:]:
    w,x,a,e=torch.load(path,weights_only=True)
    print(path.stem,[(key,int(mask.sum()),e[mask].sum(0).tolist()) for key,mask in [
    ('5',(w==50)),('6',w==60),('8',w==80),('Y-',(w==80)&(x[:,1]<-.05)),('Y+',(w==80)&(x[:,1]>.05)),('side',(w==80)&(x[:,1].abs()<=.05)&(x[:,0].abs()>.05))]])
