"""核对 1024 个评测位置完全一致，并统计逐位置的成功和失败转换。"""
import csv
from pathlib import Path
from math import comb

root = Path('logs/v40')
name = (root/'selected.txt').read_text().strip()
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

a = read(Path('logs/v39/agg_16000.831290.csv'))
b = read(root/f'{name}.831290.csv')
assert len(a)==len(b)==1024
assert all((x['dx'],x['dy'])==(y['dx'],y['dy']) for x,y in zip(a,b))
for k in ('grasped','lifted','over_bin','released','success'):
    old,new = [[int(float(x[k])) for x in rows] for rows in (a,b)]
    gain = sum(x<y for x,y in zip(old,new))
    loss = sum(x>y for x,y in zip(old,new))
    n = gain+loss
    # 双侧精确 McNemar 检验只关注两次评测结果不一致的位置。
    p = min(1.,2*sum(comb(n,i) for i in range(min(gain,loss)+1))/2**n)
    print(k,sum(old),sum(new),'gained',gain,'lost',loss,'p',round(p,6))
