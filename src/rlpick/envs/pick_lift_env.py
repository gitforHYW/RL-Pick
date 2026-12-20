"""独立的抓取抬升环境。复用 V20 物理控制器，运行中全部 15 维指令由同一个 Actor 给出。"""

import torch

from rlpick.envs.curriculum import opposing_contact, pad_pair, table_contact
from rlpick.envs.lift_course import LiftCourse, FineLiftCourse, lift_counts, approach_progress
from rlpick.envs.policy_io import finger_angles
from rlpick.envs.unified_pick_place_env import UnifiedPickPlaceEnv


class PickLiftEnv(UnifiedPickPlaceEnv):
    # 维度不变，但后九个动作改为增量，旧策略不能直接载入。
    policy_version = 5
    reward_version = 22
    STARTS = ("home", "mid", "short", "close")

    def __init__(self, *args, fine=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.course = LiftCourse(self.course.enabled)
        self.fine = fine
        if fine:
            self.course = FineLiftCourse(self.course.enabled)
            self.reward_version = 23
            self.STARTS = self.course.NAMES[::-1]
            self.spans = self.tensor(self.course.SPAN[::-1])
            self.extra = self.tensor(self.course.EXTRA[::-1], torch.long)
            self.previous_gap = self.home.new_zeros(self.num_envs)
        self.full_task = False
        # 静态张手起点，不包含已夹持的状态。后续手指开合方向和抬升时机都由策略决定。
        self.ready = self.tensor([.89, -.755, -.88, -.72, -.88, -.72, -.76, -.85, .20])
        self.hand_command = self.home.new_zeros((self.num_envs, 9))
        self.action_scale[:] = self.tensor([.002, .002, .004, .009, .009, .009])

    def _finger_targets(self, action):
        # 在归一化角度坐标中累加，零动作保持当前目标。独立限制每个物理关节变化速度。
        self.hand_command.add_(.10 * action[:, 6:]).clamp_(-1., 1.)
        return finger_angles(self.hand_command, self.targets[:, self.fingers],
                             self.channels, self.minus, self.plus)

    def _observation(self, state, pads, clearance, rows=slice(None)):
        obs = super()._observation(state, pads, clearance, rows)
        # 去掉盒子坐标和放置阶段编码。提供真实接触状态、计时和手掌相对方块的位置。
        obs[:, 74:77] = ((state["cube"] - state["palm"]) / .1).clamp(-4., 4.)
        obs[:, 77] = (self.contact_steps[rows] / 15.).clamp_max(1.)
        obs[:, 78] = (self.air_steps[rows] / 6.).clamp_max(1.)
        obs[:, 79] = (self.support_steps[rows] > 0).float()
        return obs

    def _reset_poses(self):
        near = self.tensor([-.305, 1.7574, -.56, .67, -1.21, 2.061])
        high = self.tensor(self.waypoints["pregrasp"])
        poses = [self.tensor(self.waypoints["home"]), high, near.lerp(high, .35), near]
        if self.fine:
            # 仅构造复位快照，仿真运行中不会按这些角度驱动手臂。
            poses = poses[:2] + [near.lerp(high, .35 * mm / 28.) for mm in reversed(self.course.MM)]
        return poses

    def reset(self):
        # 只在初始化时测量各个静态起点。先让方块落稳，再把它临时移开，避免采集手姿时推走它。
        self.initial_obs = self.home.new_empty((self.num_envs, self.observation_dim))
        self.reset_joints = torch.empty_like(self.home)
        self.reset_cube_pose = torch.empty_like(self.start_pose)
        self.starts, pads = [], []
        poses = self._reset_poses()
        cube_pose = self.start_pose.clone()
        for index, arm in enumerate(poses):
            q = self.home.clone()
            q[:, self.arm] = arm
            if index:
                q[:, self.fingers] = torch.lerp(self.minus, self.plus, (self.ready[self.channels] + 1.) / 2.)
            self._write_state(self.ids, q, cube_pose)
            self.targets.copy_(q)
            for _ in range(12):
                self.targets[:, self.arm] = self._compensate(q[:, self.arm], self.ids.long())
                self._set_targets(self.ids)
                self._advance()
            s = self._state()
            if index == 0:
                cube, quat = s["cube"].clone(), s["cube_quat"].clone()
                cube_pose[:, 1] += .15
            pads.append(self._finger_pads())
            self.starts.append((s["q"], self.targets.clone(), cube, quat, s["palm"], s["palm_quat"],
                                q[:, self.arm], self.home.new_zeros(self.num_envs)))
        self.start_pads = torch.stack(pads)
        self.starts = tuple(torch.stack(items) for items in zip(*self.starts))
        if self.fine:
            # 用第一关实测的手掌与方块相对位置作为距离参考，仅用于计算奖励。
            self.reference = self.starts[4][-1] - self.starts[2][-1]
        self.reset_done(torch.ones_like(self.lifted))
        return self.initial_obs.clone()

    def _reset_span(self, start):
        if self.fine:
            return self.spans[start, None]
        return self.course.SPAN[self.course.level]

    def reset_done(self, done, *, first=False):
        super().reset_done(done, first=first)
        # 标准起点使用自然手形，其余各关使用相同的张手姿态。
        neutral = self.tensor([-.826, -.778, -.826, -.778, -.826, -.778, -.611, -.604, -1.])
        rows = done.nonzero(as_tuple=True)[0]
        start = self.start_id[rows]
        self.hand_command[rows] = torch.where(start[:, None] == 0, neutral, self.ready)
        if self.fine:
            # 复位后物理连杆尚未刷新，用快照坐标避免第一步获得错误的接近奖励。
            cube = self.reset_cube_pose[rows, :3] - self.origins[rows]
            self.previous_gap[rows] = (self.starts[4][start, rows] - cube - self.reference[rows]).norm(dim=1)

    def _finish_step(self, action):
        s = self._state()
        self.steps += 1
        penalty, supported, self.support_steps = table_contact(self.table_peak, self.support_steps)
        pair = opposing_contact(s["force"], s["force_vectors"])
        contact = pair & ~supported
        clearance = self._clearance(s["cube"], s["cube_quat"])
        self.contact_steps, self.air_steps, passed = lift_counts(
            contact, clearance, self.contact_steps, self.air_steps)
        pads = self._finger_pads()
        distance, far = pad_pair(pads, s["cube"])
        # 记录连续三帧都在夹持时的最低净空，避免只靠一帧碰撞弹起得分。
        height = clearance.clamp(0., self.course.HEIGHT) * contact
        verified = torch.minimum(height, self.clearance_history.amin(1))
        self.clearance_history = torch.stack((self.clearance_history[:, 1], height), dim=1)
        gain = (verified - self.best_clearance).clamp_min(0.)
        self.best_clearance += gain
        self.grasped = self.contact_steps >= 15
        self.lifted = passed
        self.phase = self.grasped.long()
        failed = s["cube"][:, 2] < -.04
        # 只奖励本回合连续夹持纪录的增长，反复松手再捏不能重复得分。
        hold_gain = (self.contact_steps.clamp_max(20) - self.best_hold).clamp_min(0)
        self.best_hold += hold_gain
        terms = {
            "approach": .008 * torch.exp(-14. * distance) * ~supported,
            "pinch": .04 * hold_gain,
            "height": 80. * gain,
            "held_height": .06 * verified / self.course.HEIGHT,
            "lift_bonus": 8. * passed,
            "table_collision": penalty,
            "failure": -2. * failed,
        }
        if self.fine:
            self.palm_z = s["palm"][:, 2]
            gap = (s["palm"] - s["cube"] - self.reference).norm(dim=1)
            terms["approach"] = approach_progress(self.previous_gap, gap, self.earned_pinch, supported)
            self.previous_gap.copy_(gap)
            # 连续三帧形成对捏后交给抬升奖励，不能反复靠近刷分。
            self.earned_pinch |= self.contact_steps >= 3
        self.last_action.copy_(action)
        info = dict(phase=self.phase, grasped=self.grasped, lifted=passed, success=passed, passed=passed,
                    rewards=terms, table_peak_n=self.table_peak, table_supported=supported,
                    blocked_pinch=pair & supported, pad_max_distance=far, pinch_contact=contact,
                    grasp_clearance=self.best_clearance.clone(), clearance=clearance,
                    contact_steps=self.contact_steps.clone(), air_steps=self.air_steps.clone())
        terminated = passed | failed
        # 起点越远，接近需要的时间越长。保留用户设置的基础步数，另加接近预算。
        limit = self.max_steps + (self.extra[self.start_id] if self.fine else (0, 48, 96, 300)[self.course.level])
        truncated = (self.steps >= limit) & ~terminated
        return self._observation(s, pads, clearance), sum(terms.values()), terminated, truncated, info

    @torch.no_grad()
    def evaluate_lift(self, model):
        """单独复位，固定测试位置，只执行策略均值。测试样本不进入 PPO 缓冲区。"""
        self.course.evaluating = True
        try:
            # 隔离随机数状态，保证各检查点在同一批方块偏移上比较。
            with torch.random.fork_rng(devices=[self.home.device.index or 0] if self.home.is_cuda else []):
                torch.random.default_generator.manual_seed(31415)
                if self.home.is_cuda:
                    torch.cuda.manual_seed(31415)
                self.reset_done(torch.ones_like(self.lifted))
            obs = self.initial_obs.clone()
            alive = torch.ones_like(self.lifted)
            success = torch.zeros_like(alive)
            descent = torch.zeros_like(self.previous_gap)
            initial_z = self.starts[4][self.start_id, self.ids.long(), 2]
            for _ in range(self.max_steps + self.course.EXTRA[self.course.level]):
                obs, _, terminal, timeout, info = self.step(model.actor(obs).tanh())
                success |= alive & info["passed"]
                descent = torch.maximum(descent, (initial_z - self.palm_z) * alive)
                alive &= ~(terminal | timeout)
            return dict(close_rate=success[::2].float().mean().item(),
                        current_rate=success[1::2].float().mean().item(),
                        mean_descent_mm=1000 * descent[1::2].mean().item())
        finally:
            self.course.evaluating = False
