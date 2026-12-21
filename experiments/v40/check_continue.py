"""同一批 1024 个初始位置对比 V40 续训前后数据。"""
from pathlib import Path
import csv

root = Path('logs/v40')
out = root/'continuation'
it = int((out/'selected.txt').read_text())
def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))

a = read(root/'final_mc_6.831290.csv')
b = read(out/f'final_mc_{it}.831290.csv')
assert len(a)==len(b)==1024
assert all((x['dx'],x['dy'])==(y['dx'],y['dy']) for x,y in zip(a,b))
for col in ['grasped','lifted','over_bin','released','success']:
    x,y = [[int(float(row[col])) for row in rows] for rows in (a,b)]
    gain = sum(i<j for i,j in zip(x,y))
    lost = sum(i>j for i,j in zip(x,y))
    print(col,sum(x),sum(y),'gained',gain,'lost',lost)
