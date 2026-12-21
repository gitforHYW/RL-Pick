#!/usr/bin/env bash
# 在 Issac 环境下执行。默认续训 50 轮并复测最佳验证检查点。
set -eo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD/experiments/v39:${PYTHONPATH:-}"
start=${1:-146}
stop=${2:-196}
out="logs/v40/level2_${stop}"
mkdir -p "$out"
python -u experiments/v40/level2.py --start "$start" --stop "$stop" 2>&1 | tee -a "$out/train.log"
selected=$(cat "$out/selected.txt")
export POSITION_CHECKPOINT="$out/final_mc_${selected}.pt"
export POSITION_RESULTS="$out"
python -u experiments/v40/position_test.py 2>&1 | tee "$out/test.log"
python - <<'PY'
import csv, os
from pathlib import Path
folder=Path(os.environ['POSITION_RESULTS'])
for path in [Path('logs/v40/position_146'),folder]:
    with (path/'position_test.csv').open() as f:
        data=list(csv.DictReader(f))
    for width,minimum in [(30,0),(50,0),(80,0),(80,50),(120,0)]:
        rows=[r for r in data if int(r['range_mm'])==width and
              max(abs(float(r['dx_m'])), abs(float(r['dy_m'])))>=minimum/1000]
        print(path,minimum,width,'mm',len(rows),'抓取/抬升/放置',
              [f"{sum(int(r[k]) for r in rows)/len(rows):.2%}" for k in ['grasped','lifted','success']])
PY
