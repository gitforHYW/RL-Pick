"""保存每一轮筛选靠前的真实策略，去重后用于新位置复测。"""
import torch
from pathlib import Path
out=Path("logs/ppo_v37")
ck=torch.load('logs/ppo_v36/run_s5ns0njz/model_12.pt',map_location='cpu',weights_only=True)
unique=[]
for path in sorted(out.glob("population_*.pt"),reverse=True):
    x,s=torch.load(path,weights_only=True)
    for j in s[:,4].topk(8).indices:
        b=x[j]
        if any((b-v).norm()<.002 for v in unique):
            continue
        unique.append(b)
        state=ck['model_state_dict'].copy()
        state['actor.4.bias']=state['actor.4.bias']+b
        label=f'cand{path.stem[-1]}_{j.item()}'
        torch.save(dict(ck,model_state_dict=state,method='search'),out/(label+'.pt'))
        print(label,s[j].tolist())
