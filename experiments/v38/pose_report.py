"""在 RLpick 项目根目录下运行，汇总 pose_test.py 的普通和 --relative 两次实测。"""
import csv
from pathlib import Path

import torch

root = Path("logs/ppo_v38")
with (root / "pose_summary.csv").open("w", newline="") as out:
    report = csv.writer(out)
    report.writerow("mode range_mm yaw_deg trials grasp lift over release placed".split())
    for mode in ("pose_test", "pose_relative"):
        folder = root / mode
        span, yaw, sample, xy, events, peak, travel = torch.load(folder / "results.pt", weights_only=True)
        if mode == "pose_test":
            # 记录基准组坐标，确保两种评估的每个角度、每个采样点完全配对。
            reference = [v[span == 30] for v in (yaw, sample, xy)]
        else:
            assert all(torch.equal(a, b) for a, b in zip(reference, (yaw, sample, xy)))
        with (folder / "episodes.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow("range_mm yaw_deg pair dx_mm dy_mm grasp lift over release placed pinch support peak_contact travel_m".split())
            writer.writerows(torch.cat([span[:, None], yaw[:, None], sample[:, None], xy,
                                        events, peak[:, None], travel[:, None]], 1).tolist())
        for width in span.unique().tolist():
            for angle in yaw.unique().tolist():
                mask = (span == width) & (yaw == angle)
                report.writerow([mode, width, angle, int(mask.sum()), *events[mask, :5].sum(0).tolist()])
