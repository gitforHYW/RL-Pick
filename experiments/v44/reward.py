"""只在最终稳定放置时计一次质量分，所有输入以米、秒为单位。"""

def quality(z):
    h,xy,v,_,down,_,seen=z.T
    # 低于目标不再加分。超过目标仍然有连续的改进空间。
    low=(1-(h-.035).relu()/.065).clamp(0,1)
    slow=(1-(v-.20).relu()/.45).clamp(0,1)
    centered=(1-(xy-.06).relu()/.05).clamp(0,1)
    # 由手真实夹持的下降量，只对进入盒口后的部分计分。
    descent=(down/.035).clamp(0,1)
    return seen*(.46*low+.32*slow+.12*descent+.10*centered)

def terminal_score(z):
    # 保留原有成功价值。调用者还会乘首次成功标志，失败回合始终为 0。
    return .30+quality(z)

def gentle(z):
    # 独立报告轻放率，不要求精确对中。
    return (z[:,0]<=.035)&(z[:,2]<=.20)&(z[:,4]>=.02)&z[:,6].bool()
