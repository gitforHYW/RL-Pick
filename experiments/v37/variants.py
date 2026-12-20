"""测试抓取时盒子相对坐标对策略稳定性的影响。只改首层权重，不改环境与动作。"""
from pathlib import Path
import torch
out=Path('logs/ppo_v37')
ck=torch.load('logs/ppo_v36/run_s5ns0njz/model_12.pt',map_location='cpu',weights_only=True)
# 以原来桌面、盒心和静止方块中心的标称相对位置为中心缩放。
center=torch.tensor([-.05,.33,.092])/.30
for idx,scale in enumerate([0.,.25,.5,.75,1.25]):
    state={k:v.clone() for k,v in ck['model_state_dict'].items()}
    w=state['actor.0.weight'][:,92:95]
    state['actor.0.bias']+=(1-scale)*(w@center)
    w.mul_(scale)
    torch.save(dict(ck,model_state_dict=state,method='input_scale'),out/f'scale{idx}.pt')
