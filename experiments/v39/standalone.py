"""只加载学生，使用独立种子测试。例：python experiments/v39/standalone.py logs/v39/student_16000.pt"""
import argparse
import csv
import time
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('checkpoint', type=Path)
parser.add_argument('--size', type=int)
parser.add_argument('--play', action='store_true', help='打开 Isaac Sim 窗口循环回放')
parser.add_argument('--episodes', type=int, default=0, help='回放总回合数，0 表示持续到关闭窗口')
parser.add_argument('--seed', type=int, default=831290)
parser.add_argument('--range-mm', type=int, default=30, help='方块初始 XY 各轴随机半宽，单位毫米')
args = parser.parse_args()
if args.range_mm < 0:
    parser.error('方块随机半宽不能为负')
# 只改复位分布，Student.features 的固定归一化尺度仍然为 3 cm。
span = args.range_mm / 1000
if args.size is None:
    args.size = 1 if args.play else 1024
from isaacsim import SimulationApp
app = SimulationApp({'headless': not args.play})
import torch
from student import Student, features
from rlpick.envs.forward_lift_env import ForwardLiftEnv


@torch.no_grad()
def run():
    actor = Student().cuda().eval()
    actor.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location='cpu'))
    env = ForwardLiftEnv(args.size, max_steps=180, render=args.play, training=False,
                         place=True, device=torch.device('cuda:0'), fixed_box_offset=(.0375,.020))
    env.reset()
    if args.play:
        env.frame_camera()
        env.action_scale = actor.scale.clone()
        # 固定初始坐标副本，每次从原点重新采样，防止偏移逐轮累加。
        origin = env.starts[2][0,:,:2].clone()
        rng = torch.Generator().manual_seed(args.seed)
        xy = torch.zeros_like(origin)
        done = torch.ones_like(env.lifted)
        obs = env.initial_obs.clone()
        completed = 0
        while app.is_running():
            start = time.monotonic()
            if done.any():
                # 并行回放时只重置已结束的机器人。
                xy[done] = (torch.rand(int(done.sum()),2,generator=rng)*(2*span)-span).cuda()
                env.starts[2][0,done,:2] = origin[done] + xy[done]
                env.reset_done(done)
                obs[done] = env.initial_obs[done]
            obs,_,terminated,timeout,info = env.step(actor(features(obs,xy)))
            done = terminated | timeout
            if done.any():
                completed += int(done.sum())
                print(f"累计回合 {completed}，本批成功放置 {int(info['success'][done].sum())}/{int(done.sum())}", flush=True)
                if args.episodes and completed >= args.episodes:
                    return
            # 仿真每个控制步对应 1/30 秒，限制回放速度以便观察。
            time.sleep(max(0., 1/30 - (time.monotonic()-start)))
        return
    # 初始方块偏移来自本次复位。每个环境只取第一回合，防止短回合重复计数。
    xy = (torch.rand(args.size,2,generator=torch.Generator().manual_seed(args.seed))*(2*span)-span).cuda()
    env.starts[2][0,:,:2] += xy
    live = torch.ones_like(env.lifted)
    env.reset_done(live)
    obs = env.initial_obs.clone()
    env.action_scale = actor.scale.clone()
    keys = ('grasped','lifted','over_bin','released','success')
    events = live.new_zeros(args.size,len(keys))
    for step in range(732):
        # 这是唯一的动作来源。仿真事件只用于计分。
        action = actor(features(obs,xy))
        obs,_,t,u,f = env.step(action)
        events |= live[:,None] & torch.stack([f[k] for k in keys],1)
        live &= ~(t|u)
        if step%100==99: print(step,events.sum(0).tolist(),flush=True)
        if not live.any(): break
    suffix = '' if args.range_mm==30 else f'.{args.range_mm}mm'
    dest = args.checkpoint.with_suffix(f'.{args.seed}{suffix}.csv')
    with dest.open('w') as file:
        writer = csv.writer(file)
        writer.writerow(['dx','dy',*keys])
        writer.writerows(torch.cat((xy,events),1).cpu().tolist())
    print('RESULT',events.sum(0).tolist(),flush=True)


try: run()
finally: app.close()
