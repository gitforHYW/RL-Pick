"""离线统计独立评测。速度、高度只统计成功回合，轻放率分母使用全部回合。"""
import csv
from pathlib import Path
import numpy as np
root=Path('logs/v45')
with (root/'test_45978.csv').open() as f:
    data=list(csv.DictReader(f))
with (root/'summary.csv').open('w') as f:
    wr=csv.writer(f)
    wr.writerow(['model','mm','n','placed','gentle','held_into_bin','free_under_35mm','h_mm','speed','xy_mm','descent_mm','free_h_mm','free_speed','near_floor_speed','near_floor_vz','vertical_before_free','free_before_impact'])
    for model in dict.fromkeys(r['it'] for r in data):
        for span in (30,50,80):
            rows=[r for r in data if int(float(r['mm']))==span and r['it']==model]
            stats=[r for r in rows if float(r['success'])]
            def val(key):
                return np.array([float(r[key]) for r in stats])
            def med(key,scale=1):
                return round(float(np.nanmedian(val(key)))*scale,4)
            line=[model,span,len(rows),len(stats),int(val('gentle').sum()),sum(val('height')<.052),
                  sum(val('free_height')<=.035),med('height',1000),med('speed'),med('error',1000),
                  med('descent',1000),med('free_height',1000),med('free_speed'),med('approach_v'),med('approach_vz'),med('vz'),sum(val('free_height')>.005)]
            wr.writerow(line)
            print(*line)
