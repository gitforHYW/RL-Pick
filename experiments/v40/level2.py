"""第二阶段沿用单 Actor 和终局放置奖励，仅改变初始 XY 分布。"""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--start', type=int, default=146)
parser.add_argument('--stop', type=int, default=196)
args = parser.parse_args()
if args.start < 146 or args.stop <= args.start or (args.stop-args.start)%5:
    parser.error('从第146轮或之后的检查点续训，增加轮数必须是5的正倍数')
root = Path('logs/v40')
src = root/('level1_146' if args.start==146 else f'level2_{args.start}')
out = root/f'level2_{args.stop}'
for name in ('training','final_mc'):
    path = src/f'{name}_{args.start}.pt'
    if not path.is_file():
        parser.error(f'未找到 {path}')
if out.exists() and any(out.glob('training_*.pt')):
    parser.error(f'{out} 已有训练结果，请指定新的结束轮次')

if __name__ == '__main__':
    from level1 import app, main
    try:
        main(args.start,args.stop,src,out,core_m=.05,outer_m=.08)
    finally:
        app.close()
