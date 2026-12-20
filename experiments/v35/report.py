"""读取两次 Isaac Sim 评估的逐帧数据，统一汇总每种方法的回合表现。"""
import csv
from pathlib import Path
import sys
import torch

folder=Path(sys.argv[1])
cases=['control','quiet','slow','both','no_penalty','after_lift']
with (folder/'summary.csv').open('w') as file:
    writer=csv.writer(file)
    writer.writerow(['test','method','episodes','grasp','lift','over','release','place','carry','hold','drop','return','carry_per_lift','drops_per_lift'])
    for test in ['before','after','holdout']:
        data=torch.load(folder/(test+'.pt'),weights_only=True,map_location='cpu')
        # 训练时数据轴是时间、位置、方案、指标。独立复测把方案维移到了第二位。
        names=cases
        if test=='holdout':
            data=data.transpose(1,2)
            names=['original']+sorted(cases)
        for name,m in zip(names,data.unbind(2)):
            counts=m.amax(0)[:,:5].sum(0).long().tolist()
            totals=m.sum(0)[:,5:]
            means=totals.mean(0).tolist()
            conditional=[totals[:,0].sum().item()/counts[1],-totals[:,2].sum().item()/2/counts[1]] if counts[1] else []
            row=[test,name,m.size(1),*counts,*[round(x,4) for x in means+conditional]]
            print(*row)
            writer.writerow(row)
