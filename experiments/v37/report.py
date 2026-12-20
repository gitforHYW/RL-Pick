"""从按回合保存的首回合评估张量生成 CSV，附上配对差异和放稳比例。"""
from pathlib import Path
import csv
import torch
root=Path('logs/ppo_v37')
with (root/'report.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['测试种子','检查点','回合数','夹持','抬升','到达','脱手','放稳','抬升率','放稳率','放稳率相对基线变化','配对差异95%区间下限','上限'])
    for path in sorted(root.glob('eval_*.pt')):
        models,boxes,cubes,events=torch.load(path,map_location='cpu',weights_only=True)
        n=len(events)
        for i,name in enumerate(models):
            counts=events[:,i].sum(0).tolist()
            # 共享同一组起始位置，比较逐对 0/1 差异的样本均值。
            d=events[:,i,-1].float()-events[:,0,-1].float()
            diff=d.mean().item()
            margin=1.96*d.std().item()/n**.5
            writer.writerow([path.stem,name,n,*counts,counts[1]/n,counts[-1]/n,diff,diff-margin,diff+margin])
