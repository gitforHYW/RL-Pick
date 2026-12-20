"""V35 真实轨迹预热与独立评估保护。"""
from copy import deepcopy
import torch
from .actor_critic import xyz_history


@torch.no_grad()
def stagger(env, model):
    """从标准起点真实运行，分批重新出发。预热数据不参与 PPO 更新。"""
    all_rows = torch.ones_like(env.lifted)
    env.reset_done(all_rows)
    obs = env.initial_obs.clone()
    history = xyz_history(obs)
    horizon = env.max_steps + env.course.EXTRA[env.course.level]
    # 32 组均匀分布在完整回合内。只重置起跑时间，不写入任何中间手形或物体位姿。
    groups = min(32, len(obs))
    group = torch.arange(len(obs), device=obs.device) % groups
    schedule = {round(i*horizon/groups): i for i in range(1, groups)}
    for step in range(1, max(schedule, default=0)+1):
        action, raw, *_ = model.sample_action(obs, history)
        previous = obs
        obs, _, terminal, timeout, _ = env.step(action)
        reset = terminal | timeout
        if step in schedule:
            reset |= group == schedule[step]
        history = xyz_history(previous, raw, reset)
        env.reset_done(reset)
        obs = torch.where(reset[:, None], env.initial_obs, obs)
    return obs, history


class Retention:
    """保留通过评估的权重和 Adam 动量，避免回滚后旧动量再次将策略推离。"""
    def __init__(self, model, optimizer, baseline, update):
        self.best = None
        self.peak = 0.
        self.check(model, optimizer, baseline, update)

    def check(self, model, optimizer, result, update):
        lift = result['lift_rate']
        # 以历史最高抬升率设定固定底线，防止多次小退步累积。
        if lift < self.peak - .10:
            model.load_state_dict(self.weights)
            optimizer.load_state_dict(deepcopy(self.state))
            return True
        self.peak = max(self.peak, lift)
        score = (result['place_rate'], result['over_rate'], lift, result['grasp_rate'])
        if self.best is None or score > self.best or self.saved_lift < self.peak - .10:
            self.best, self.saved_lift, self.update = score, lift, update
            self.weights = deepcopy(model.state_dict())
            self.state = deepcopy(optimizer.state_dict())
        return False
