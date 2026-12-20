"""在十字形的五个偏移上挑选权重，再用四角偏移检查。所有比较均用实际 PPO 折扣。"""
import torch
import itertools
from score import OUT,save,WEIGHTS,OLD,GAMMA

def runs():
    for src in ('physics','stress','split'):
        d=torch.load(OUT/(src+'.pt'),weights_only=True)
        x=torch.load(OUT/(src+'_steps.pt'),weights_only=True)
        valid=x["valid"]
        discounts=valid*(GAMMA**torch.arange(len(valid)))[:,None]
        # 动作是 [-1,1] 的增量命令。比较是否需要单独惩罚相邻帧突然反向。
        jerk=(d['act'].diff(dim=0,prepend=d['act'][:1]).abs().amax(2)-.8).relu()
        basic=[(x[k]*discounts).sum(0)/v for k,v in WEIGHTS.items() if k!='jerk']
        yield d,x,torch.stack(basic+[-(jerk*discounts).sum(0)],1)


def compare():
    labels=[]
    parts=[]
    for d,x,values in runs():
        labels.extend([(s,('split_' if 'curl' in [n for _,n in d['names']] else '')+c) for s,c in d['names']])
        parts.append(values)
    keys=[k for k in WEIGHTS if k!='jerk']+['jerk']
    # 不假定唯一最优值。先筛掉收益顺序错误的配方，再选择满足安全余量的较小权重。
    grid=list(itertools.product([0,1,2,4],[0,.5,1,2],[0,1,2,4],[0,3,6,9],[0,4,8,12],[0,1,2,4],[0,1,2,4],[2],[0,.01,.02,.04]))
    # 分列计算节约内存，下面只对有实测约束的组合评分。
    vals=torch.cat(parts).reshape(len(labels),9,-1)
    def check(idx,w):
        v=vals[:,idx]
        scores=v.mean(1)@w.T
        def pair(s,c):return scores[labels.index((s,c))]
        margins=[]
        for s in ['short','mid']:
            r=lambda c:pair(s,c)
            for a,b,margin in [('descend','hover',.20),('descend','oscillate',.2),
                               ('descend','offset',.20),('descend','wrong_side',.4),
                               ('hold6','descend',.65),('hold32','hold6',1.),('hold44','hold32',.65),
                               ('hold6','lose48',1.),('idle','press',.7),('idle','swipe',.7),
                               ('manual','hold44',4.)]:
                margins.append(r(a)-r(b)-margin)
            # 手臂主动下降应优于只弯手指、原地转腕。作用于真实物理轨迹。
            for control in ("curl","extend","search","wrist"):
                margins.append(r("split_arm")-r("split_"+control)-.25)
        # 两个可控输入的单因子测试，独立改变掌心位置或指位，另一项保持常数。
        # 作为设计目标，下降 4 cm 或指位改善 4 cm，至少能覆盖一次 0.2 分的扰动。
        margins.append(w[:,0]*(.06/.10-.06/.14)*GAMMA-.2)
        margins.append(w[:,1]*(.04/.06-.04/.10)*GAMMA-.2)
        # 掉出桌面比正常超时至少多扣 1.5 分。真实轨迹未发生该事件，另做注入测试。
        margins.append(w[:,7]-1.5)
        # 同样成功的轨迹也要比较。选用实际成功的副本，避免将失败本身的低分算成抖动损失。
        def avg(c):
            z=v[[i for i,(_,case) in enumerate(labels) if case==c]].flatten(0,1)
            return z[z[:,4]>0].mean(0)@w.T
        margins.append(avg('natural')-avg('jitter')-.75)
        # 跨初态检查成功和失败的最坏间隔。分块以限制 RAM。
        z=v.flatten(0,1)
        margins.append((z[z[:,4]>0]@w.T).amin(0)-(z[z[:,4]==0]@w.T).amax(0)-4.)
        return torch.stack(margins).amin(0)
    w=torch.tensor(grid,dtype=torch.float32)
    def sweep(idx):
        return torch.cat([check(idx,b) for b in w.split(1024)])
    fit=sweep([1,3,4,5,7])
    ok=fit>=0
    print("候选数、满足约束数",len(w),ok.sum().item())
    # 筛选范围包含每个单项完全移除的对照。偏好低总尺度，抖动权重按每回合 100 步折算。
    cost=w.sum(1)+99*w[:,-1]
    winner=int(cost.masked_fill(~ok,float('inf')).argmin()) if ok.any() else int(fit.argmax())
    print('候选',dict(zip(keys,grid[winner])),float(fit[winner]))
    chosen=w[winner]
    test=torch.stack([chosen]+[chosen*mask for mask in 1.-torch.eye(len(keys))])
    checks=check([0,2,6,8],test)
    print('四角最小余量及各项移除',checks.tolist())
    save('ablation.csv',[dict(removed=k,margin=float(m)) for k,m in zip(['none']+keys,checks)])
    save('selection.csv',[dict(term=k,weight=float(v),admissible=str(sorted(set(w[ok,i].tolist())))) for i,(k,v) in enumerate(zip(keys,chosen))])
if __name__=='__main__':
    compare()
