"""合并训练日志和同位置检查点复测，生成可离线阅读的报告。"""
from pathlib import Path
import csv, json, sys

folder = Path(sys.argv[1])
logs = [json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
grid = [{k:float(v) for k,v in row.items()} for row in csv.DictReader((folder/'grid.csv').open())]
last = logs[-1]
evals = [x for x in logs if 'evaluation' in x]
episodes = sum(x['completed_episodes'] for x in logs)
grips = sum(round(x['completed_episodes']*(x['mean_episode_grasped'] or 0)) for x in logs)
successes = sum(round(x['completed_episodes']*(x['mean_episode_success'] or 0)) for x in logs)
lines = [
    '# RLpick V27 抓取抬升实验',
    '',
    f"从零训练 {last['update']} 次 PPO 更新，{last['num_envs']} 个并行环境，每次采样 {last['rollout_steps_per_env']} 步，合计 {last['total_steps']:,} 条训练样本。种子 17，学习率 0.0003。全部从 home 出发，方块在 XY 各 ±6 mm 内随机偏移。每回合最多 372 步。每 124 轮和训练结束时单独评估，评估不参与 PPO 更新。",
    '',
    '## 奖励与成功判定',
    '',
    '高度进度为方块中心相对回合起点的上升量除以 10 cm，截断到 [0, 1]。单步高度分为 6 × (0.997 × 本步进度 − 上步进度)。无需接触即可得分，回落会收回进度。推动、持续撑桌、掉桌、指令跳变惩罚都减半。完整成功仍要求相向夹持连续 15 步，最后 6 步方块最低点离桌至少 10 cm。夹持、接近和成功奖金保留原权重。',
    '',
    f'训练期间完整结束 {episodes:,} 回合，其中 {grips} 回合曾连续有效夹持至少 15 步，{successes} 回合完整成功。末尾未结束的回合不计入该分母。最后课程为 {last["next_goal"]}。',
    '',
    '## 固定评估集',
    '',
    '每次分别对 256 个副本关闭探索。中心升高取每个回合最大值的均值。有效净空取所有副本中连续三步对捏期间的最高验证值。撑桌时间是每回合的平均累计时间。距离为结束时掌心相对抓取参考点的平均误差。',
    '',
    '|轮次|掌心误差 mm|中心升高 mm|最大有效净空 mm|撑桌秒|曾夹持|结束时夹持|成功|',
    '|---:|---:|---:|---:|---:|---:|---:|---:|']
for x in evals:
    e=x['evaluation']
    lines.append(f"|{x['update']}|{e['final_gap_mm']:.1f}|{e['rise_mm']:.2f}|{e['max_held_mm']:.3f}|{e['table_seconds']:.2f}|{e['ever_grip']:.2%}|{e['grasp_rate']:.2%}|{e['lift_rate']:.2%}|")
lines += ['', '## 同位置复测', '',
    f"共 {len(grid)} 个检查点，各自使用同一组 5 × 5 方块位置，合计 {int(sum(g['n'] for g in grid))} 回合。所有数据在首次终止时截断。下面三项高度均取该模型的最大值，可能来自不同副本或不同时间。中心升高也可能来自倾斜或碰撞。详情见 grid.csv。",
    '', '|轮次|掌心误差 mm|中心峰值 mm|底面峰值 mm|有效净空 mm|最长夹持步数|结束时夹持数|成功数|',
    '|---:|---:|---:|---:|---:|---:|---:|---:|']
for g in grid:
    lines.append(f"|{g['update']:.0f}|{g['gap_mm']:.1f}|{g['peak_rise_mm']:.2f}|{g['peak_clearance_mm']:.3f}|{g['peak_held_mm']:.3f}|{g['max_hold']:.0f}|{g['end_hold']:.0f}|{g['success']:.0f}|")
lines += ['', '## 查看方法', '', '在 RLpick 目录激活 Issac 后运行以下命令，查看最终策略。', '', '```bash',
          f"python scripts/play_ppo.py {folder}/model_{last['update']:04d}.pt --num-envs 4 --episodes 12 --randomize",
          '```','','本次只使用一个训练种子，同时调整了高度分和惩罚，无法单独估计各改动的因果效果。']
(folder/'report.md').write_text('\n'.join(lines)+'\n')
