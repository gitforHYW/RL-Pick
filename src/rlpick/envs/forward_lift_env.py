"""V31 正向课程。绝对手形控制和近距离包围奖励，不导入任何诊断用的动作或模型。"""
import torch
from rlpick.envs.transport import Transport
from rlpick.envs.parallel_pick_place_env import rotate
from rlpick.envs.pick_place_env import BIN_RIM_Z, BIN_FLOOR_Z, CUBE_HALF_SIZE
from rlpick.envs.opposition import LOCAL, pad_directions, directed_potential
from rlpick.envs.pick_lift_env import PickLiftEnv
from rlpick.envs.policy_io import FORWARD_OBS_DIM, relative_pad_positions, absolute_finger_targets, remap_grasp_channels
from rlpick.envs.curriculum import opposing_contact
from rlpick.envs.forward_reward import GAMMA, enclosure, posture_cost, ForwardCourse, Score, geometry, weighted, achievements, finger_record_progress


class ForwardLiftEnv(PickLiftEnv):
    reward_version = 31
    policy_version = 8
    observation_dim = FORWARD_OBS_DIM
    STARTS = ("home",)

    def __init__(self, *args, legacy_reward=None, mapped_hand=None, opposed=False, place=False,
                 cube_span=.006, box_span=.02, fixed_box_offset=None, **kwargs):
        # 半宽按米表示，仅在启用位置随机化时使用，历史模型沿用原范围。
        self.cube_span = cube_span
        self.box_span = box_span
        self.fixed_box_offset = fixed_box_offset
        # 历史检查点保留原 80 维输入和原惩罚尺度。
        # V30 仍用 V29 奖励。按策略接口版本选择映射，确保旧模型动作含义不变。
        self.placing = place or legacy_reward in (34,35)
        if self.placing:
            self.reward_version = 34 if legacy_reward == 34 else 35
            self.observation_dim = FORWARD_OBS_DIM + 5
        elif opposed or legacy_reward == 32:
            self.reward_version = 32
        elif legacy_reward == 29:
            self.reward_version = 29
            self.policy_version = 8 if mapped_hand else 7
        elif legacy_reward == 28:
            self.reward_version = 28
            self.policy_version = 6
        elif legacy_reward is not None and legacy_reward < 28:
            self.reward_version = legacy_reward
            self.policy_version = PickLiftEnv.policy_version
            self.observation_dim = PickLiftEnv.observation_dim
        super().__init__(*args, **kwargs)
        if self.reward_version in (32,34,35):
            self.pad_axes = torch.nn.functional.normalize(self.tensor(LOCAL), dim=-1)
        if self.reward_version in (31, 32, 34, 35):
            self.previous_enclosure = self.home.new_zeros(self.num_envs)
        elif self.reward_version == 29:
            self.best_pad_distance = self.home.new_zeros((self.num_envs, 4))
        self.course = ForwardCourse(self.course.enabled)
        if self.placing:
            self.transport = Transport(self.home.new_zeros((self.num_envs,3)), retention=self.reward_version == 35)
            self.course.NAMES = ("approach","grasp","lift","place")
            self.course.REQUIRED = (.8,.6,.6,.6)
            # 各关均可直接完成放置，额外 360 步以覆盖搬运和松手时间。
            self.course.EXTRA = (552,)*4
        self.scorer = Score(self.num_envs,self.home.device,legacy=legacy_reward == 24,
                            legacy_table=legacy_reward in (24, 25), direct_lift=self.reward_version >= 27,
                            penalty_scale=.25 if self.reward_version >= 28 else .5)

        # V24 物理试验记录的掌心相对方块偏移，单位米。只用于测距，启动时无需摆出抓取姿态。
        self.palm_offset = self.tensor([-.03656769, -.04091263, .13455844]).expand(self.num_envs, -1)

    def _finger_targets(self, action):
        if self.policy_version < 7:
            return super()._finger_targets(action)
        # 仅替换手部控制，前六维继续走原有末端增量 IK。
        hand = action[:, 6:]
        if self.policy_version == 8:
            hand = remap_grasp_channels(hand)
        return absolute_finger_targets(hand, self.targets[:, self.fingers],
                                       self.channels, self.neutral, self.minus, self.plus)

    def _observation(self, state, pads, clearance, rows=slice(None)):
        # 首帧使用复位快照，后续使用仿真实测位置。父类已经按 rows 选取了对应的状态和指腹。
        obs = super()._observation(state, pads, clearance, rows)
        if self.policy_version >= 6:
            obs = torch.cat((obs, relative_pad_positions(pads, state["cube"])), dim=1)
        if self.placing:
            # 保留旧的 92 列，另加盒口上方相对目标和两个阶段标志。
            obs = torch.cat((obs,(self.release_target[rows]-state["cube"])/.30,
                             self.transport.lifted[rows,None],self.transport.over[rows,None]),1)
        return obs

    def _reset_poses(self):
        return [self.tensor(self.waypoints["home"])]

    def restore_course(self, saved):
        # 历史检查点的第 4 关也是抬升，合并到当前最后一关。
        super().restore_course(dict(saved, level=min(saved["level"],len(self.course.NAMES)-1)))

    def _reset_span(self, start):
        # 随机偏移与对照训练一致，前向课程不根据方块位置移动手臂。
        return self.cube_span

    def reset_done(self, done, *, first=False):
        super().reset_done(done,first=first)
        rows=done.nonzero(as_tuple=True)[0]
        start=self.start_id[rows]
        cube=self.reset_cube_pose[rows,:3]-self.origins[rows]
        gap,pair=geometry(self.starts[4][start,rows],cube,self.start_pads[start,rows],self.palm_offset[rows])
        if self.placing:
            self.transport.reset(rows,cube)
            self.initial_obs[rows,-2:] = 0.
        self.scorer.reset(rows,cube,gap,pair)
        if self.reward_version in (32,34,35):
            # 标准起点在 10 cm 外，门控为零。避免读取复位前的连杆姿态。
            self.previous_enclosure[rows] = 0.
        elif self.reward_version == 31:
            # 每个副本独立复位，不能把上一回合的包围分带到下一回合。
            self.previous_enclosure[rows], _ = enclosure(
                gap, self.start_pads[start, rows], cube, self.scorer.hold[rows])
        elif self.reward_version == 29:
            # 只重置本次复位的行，使用快照避免读到上一回合的指腹位置。
            self.best_pad_distance[rows] = (self.start_pads[start,rows] - cube[:,None]).norm(dim=2)

    def _finish_step(self,action):
        s=self._state()
        self.steps+=1
        pads=self._finger_pads()
        h=self._clearance(s['cube'],s['cube_quat'])
        gap,pair=geometry(s['palm'],s['cube'],pads,self.palm_offset)
        score=self.scorer
        raw,passed,failed,contact,verified=score.step(
            gap,pair,s['cube'],h,s['force_vectors'],self.table_peak,action)
        if self.reward_version in (31, 32, 34, 35):
            # 先乘距离门控，再做折扣差分。后退或松手会结算已取得的进度，避免反复越界刷分。
            current, gate = enclosure(gap, pads, s["cube"], score.hold)
            if self.reward_version in (32,34,35):
                # 读取四个末节的世界姿态，不改变末端控制器和手指目标。
                q = self.robot.get_link_transforms()[:, self.tip_ids, 3:]
                normals = pad_directions(q, self.pad_axes)
                current = directed_potential(gap, pads - s["cube"][:, None], normals, power=4 if self.placing else 1)
            raw["fingers"] = GAMMA * current - self.previous_enclosure
            self.previous_enclosure = current
        elif self.reward_version == 29:
            # 替换旧的两侧指位进度。原两侧位置误差仅用于诊断和接近关判定。
            raw["fingers"], self.best_pad_distance = finger_record_progress(
                self.best_pad_distance, pads, s["cube"])
        rewards=weighted(raw)
        if self.reward_version in (31, 32, 34, 35):
            rewards["posture"] = -posture_cost(s["q"][:, self.fingers], self.neutral, gate)
        # 使用独立存储，复位时父类写入计数不能篡改已返回的观测和统计量。
        self.contact_steps.copy_(score.hold)
        self.air_steps.copy_(score.air)
        supported=self.table_peak>=5.
        self.support_steps=torch.where(supported,self.support_steps+1,0)
        self.last_action.copy_(action)
        self.grasped=score.hold>=15
        self.lifted=passed
        self.phase=self.grasped.long()
        self.best_clearance=torch.maximum(self.best_clearance,verified)
        # 同步记录实际中心上升和有夹持的离桌净空，区分翻滚、弹起与抓取。
        rise = (s["cube"][:,2]-score.base[:,2]).relu()
        goals=achievements(score,passed,failed)
        success = passed
        if self.placing:
            # 方块转动时用三个局部轴投影计算完整外包尺寸，避免只看中心就判入盒。
            extent = rotate(s["cube_quat"][:,None],self.axes).abs().sum(1)*CUBE_HALF_SIZE
            success = self.transport.step(rewards,passed,contact,s["cube"],score.base,h,
                s["cube"]-self.bin_position,extent,self.bin_half_xy,BIN_RIM_Z,BIN_FLOOR_Z,
                s["force"],s["velocity"])
            self.lifted = self.transport.lifted.clone()
            goals[:,:3] |= self.lifted[:,None]
            goals = torch.cat((goals,success[:,None]),1)
        terminated=success|failed
        # 仅完整抬升或掉出桌面提前结束，接近和夹持通过后仍能探索下一段动作。
        limit=self.max_steps+self.course.EXTRA[self.course.level]
        timeout=(self.steps>=limit)&~terminated
        info=dict(grasped=self.grasped,lifted=self.lifted,success=success,passed=goals[:,self.course.level],
                  goals=goals,phase=self.phase,rewards=rewards,table_peak_n=self.table_peak,
                  table_supported=supported,blocked_pinch=supported & opposing_contact(s["force"],s["force_vectors"]),
                  pad_max_distance=(pads[:,:2]-s['cube'][:,None]).norm(dim=2).amax(1),
                  pinch_contact=contact,grasp_clearance=self.best_clearance.clone(),clearance=h,
                  rise=rise,gap=gap,pair=pair,contact_steps=score.hold,air_steps=score.air)
        if self.placing:
            info.update(over_bin=self.transport.over.clone(), released=self.transport.released.clone())
        return self._observation(s,pads,h),sum(rewards.values()),terminated,timeout,info

    @torch.no_grad()
    def evaluate_lift(self,model):
        # 独立、固定的测试位置。所有副本各计一次，不让提前成功的副本反复投票。
        device=self.home.device
        with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
            torch.random.default_generator.manual_seed(31415)
            if device.type=='cuda':
                torch.cuda.manual_seed(31415)
            self.reset_done(torch.ones_like(self.lifted))
        obs=self.initial_obs.clone()
        live=torch.ones_like(self.lifted)
        result=live.new_zeros((len(live),len(self.course.NAMES)))
        gap=self.home.new_zeros(len(live))
        touch=torch.zeros_like(live)
        over=torch.zeros_like(live)
        released=torch.zeros_like(live)
        rise, held, air, duration = (torch.zeros_like(gap) for _ in range(4))
        longest = torch.zeros_like(gap)
        for _ in range(self.max_steps+self.course.EXTRA[self.course.level]):
            obs,_,terminal,timeout,f=self.step(model.actor(obs).tanh())
            end=live & (terminal | timeout)
            if self.placing:
                over |= live & f["over_bin"]
                released |= live & f["released"]
            touch |= live & f['table_supported']
            rise = torch.maximum(rise, live*f["rise"])
            held = torch.maximum(held, live*f["grasp_clearance"])
            air = torch.maximum(air, live*f["clearance"])
            longest = torch.maximum(longest, live*f["contact_steps"])
            duration += live & f["table_supported"]
            gap=torch.where(end,f['gap'],gap)
            result |= f['goals'] & end[:,None]
            live &= ~end
        rates=result.float().mean(0).tolist()
        rate = rates[self.course.level]
        by_start = {"home": rate}
        return dict(place_rate=rates[3] if self.placing else 0., over_rate=over.float().mean().item(),
                    release_rate=released.float().mean().item(),rise_mm=1000*rise.mean().item(), max_rise_mm=1000*rise.max().item(),
                    max_held_mm=1000*held.max().item(),max_air_mm=1000*air.max().item(),
                    ever_grip=(longest>=15).float().mean().item(),table_seconds=duration.mean().item()/30,
                    current_rate=rate, by_start=by_start, approach_rate=rates[0],grasp_rate=rates[1],
                    lift_rate=rates[2],final_gap_mm=1000*gap.mean().item(),table_rate=touch.float().mean().item())
