"""PiPER 单策略抓放。复用并行物理接口，单独定义课程、增量控制和奖励。"""

import torch
from pxr import Gf, PhysxSchema, Usd, UsdPhysics

from rlpick.envs.curriculum import (
    REWARD_VERSION, Curriculum, clearance_record, grasp_progress, incremental_grip, lost_event,
    opposing_contact, pad_errors, pad_pair, reach_reward, record_progress, release_event, stage_rewards, table_contact,
)
from rlpick.envs.policy_io import (
    ACTION_DIM, ANGLE_MINUS, ANGLE_PLUS, JOINT_CHANNELS, OBS_DIM, POLICY_VERSION,
    HAND_CHANNELS, absolute_grip, finger_angles, joint_observation,
    hand_anchors, hand_angles, hand_released, initial_hand, normalized_observation,
)
from rlpick.envs.pick_place_env import BIN_RIM_Z, CUBE_HALF_SIZE
from rlpick.envs.parallel_pick_place_env import ParallelPickPlaceEnv, rotate
from rlpick.sim.scene import BIN_POSITION, TABLE_TOP_Z


class UnifiedPickPlaceEnv(ParallelPickPlaceEnv):
    contact_fingers = ("index", "thumb", "middle", "ring")  # 保留旧网络的前两列顺序。
    observation_dim = OBS_DIM
    action_dim = ACTION_DIM
    policy_version = POLICY_VERSION
    use_bounded_ik = True
    controller_version = 20
    reward_version = REWARD_VERSION

    def __init__(self, num_envs, *, max_steps, render, device, training=True, randomize=False,
                 legacy_dim=None, use_bounded_ik=True):
        # 旧回放必须在建立物理场景前选择控制器，以保留当时的求解精度。
        self.use_bounded_ik = use_bounded_ik and legacy_dim is None
        # 仅旧模型回放使用原始观测和控制，禁止误用旧接口训练。
        if legacy_dim is not None:
            if training or legacy_dim not in (43, 53, 93, 99):
                raise ValueError("旧版观测仅支持 43、53、93 或 99 维检查点回放。")
            self.observation_dim = legacy_dim
            self.action_dim = 12 if legacy_dim == 53 else 7
        self.legacy_dim = legacy_dim
        self.course = Curriculum(training)
        self.randomize = randomize
        # 父类的 lift_only 开启带目标保持的 IK，子类的 _finish_step 决定本关终止条件。
        super().__init__(num_envs, max_steps=max_steps, render=render, device=device,
                         grasp_plan="top", lift_only=True, full_task=True)
        # PhysX 可能重新排序环境，按机器人路径取回每行实际的盒子坐标。
        self.bin_position = self.tensor([self.boxes[path.split("/PiPERAllegro")[0]]
                                         for path in self.robot.prim_paths])
        self.release_target = self.release_target + self.bin_position - self.tensor(BIN_POSITION)
        # 由桌面夹持实测得到掌心坐标下的抓取中心，训练与自然起点回放使用相同标定。
        # 局部向量 = 手掌旋转矩阵的转置 @ (方块中心 - 手掌原点)，单位为米。
        self.pinch = self.tensor([.00158133, -.05536345, .12094295])
        if legacy_dim is None:
            # 常量只需上传 GPU 一次。复位时侧摆也固定为零，避免开局跳变。
            self.channels = self.tensor(JOINT_CHANNELS, torch.long)
            self.minus = self.tensor(ANGLE_MINUS)
            self.plus = self.tensor(ANGLE_PLUS)
            self.open[0] = 0.
        elif legacy_dim == 53:
            self.grip_target = self.home.new_zeros((num_envs, 6))
            self.channels = self.tensor(HAND_CHANNELS, torch.long)
            self.anchors = hand_anchors(self.neutral, self.open, self.closed)
        else:
            self.grip_target = torch.zeros_like(self.previous_distance)
        self.lost_steps = torch.zeros_like(self.contact_steps)
        # 末节碰撞网格沿局部 X 延伸到 61.8 / 77.4 mm。往回约 12 mm 近似指腹中心。
        names = self.robot.shared_metatype.link_names
        self.tip_ids = [names.index(f"{finger}_link_3") for finger in self.contact_fingers]
        self.tip_offsets = self.tensor([[.065 if f == "thumb" else .050, 0., 0.] for f in self.contact_fingers])
        # 并行环境分别记录持续净空和一次性事件，局部复位只更新对应行。
        self.clearance_history = self.home.new_zeros((self.num_envs, 2))
        self.loss_armed = torch.zeros_like(self.lifted)
        self.release_paid = torch.zeros_like(self.lifted)
        self.was_touching = torch.zeros_like(self.lifted)
        self.best_target_distance = torch.zeros_like(self.previous_distance)
        self.best_hold = torch.zeros_like(self.contact_steps)
        self.air_steps = torch.zeros_like(self.contact_steps)
        self.best_clearance = torch.zeros_like(self.previous_distance)

        # 每个传感器只匹配自己副本的桌板，排除方块接触、手指自碰和固定底座。
        roots = [path.split("/PiPERAllegro")[0] for path in self.robot.prim_paths]
        sensors = [root + link for root in roots for link in self.hand_links]
        filters = [[root + "/Table/Top"] for root in roots for _ in self.hand_links]
        self.table_view = self.sim.create_rigid_contact_view(sensors, filters)
        rows = {path: i for i, path in enumerate(self.table_view.sensor_paths)}
        self.table_order = self.tensor([rows[path] for path in sensors], torch.long)
        self.table_peak = torch.zeros_like(self.previous_distance)
        self.support_steps = torch.zeros_like(self.contact_steps)

    def _prepare_table_contacts(self, stage, root, robot_path):
        if self.use_bounded_ik:
            # 撞桌时接触力可能把腕关节推过物理限位。仅在本场景提高位置约束迭代数，
            # 保持资产原文件、速度迭代数、控制频率及驱动参数不变。
            joint = stage.GetPrimAtPath(robot_path + "/Arm/root_joint")
            joint.GetAttribute("physxArticulation:solverPositionIterationCount").Set(64)
        self.hand_links = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_path + "/Arm/Allegro")):
            # 本资产的指腹碰撞网格位于末节 link_3，biotac_tip 是没有碰撞体的附属坐标系。
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and "biotac_tip" not in prim.GetName():
                self.hand_links.append(str(prim.GetPath())[len(root):])
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0)
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(root + "/Table/Top")).CreateThresholdAttr().Set(0)

    def _sample_table_contacts(self, index):
        # 120 Hz 下每个控制周期含四次物理采样，保留峰值，避免漏掉短暂撞击。
        force = self.table_view.get_contact_force_matrix(dt=self.physics_dt)
        self.table_forces = force[self.table_order].reshape(self.num_envs, -1, 3).norm(dim=2)
        current = self.table_forces.sum(dim=1)
        self.table_peak = current if index == 0 else torch.maximum(self.table_peak, current)

    def _finger_pads(self):
        """用实测的末节位姿把局部偏移转到每个副本的桌面坐标系。"""
        links = self.robot.get_link_transforms()[:, self.tip_ids]
        return links[..., :3] - self.origins[:, None] + rotate(links[..., 3:], self.tip_offsets)

    def _configure_boxes(self, stage, paths):
        # 静态碰撞体只在创建场景时移动。每个环境固定一个盒子，避免回合中移动碰撞体。
        self.boxes = {}
        span = getattr(self, "box_span", .02)
        # 指定固定偏移时所有副本共用同一盒位。方块仍可在每回合复位时独立随机。
        fixed = getattr(self, "fixed_box_offset", None)
        shifts = [fixed] * len(paths) if fixed is not None else torch.empty(len(paths), 2).uniform_(-span, span).tolist()
        for path, (dx, dy) in zip(paths, shifts):
            pos = BIN_POSITION
            if fixed is not None or self.course.enabled or self.randomize:
                pos = (pos[0] + dx, pos[1] + dy, pos[2])
                stage.GetPrimAtPath(path + "/BoxPlacement").GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pos))
            self.boxes[path] = pos

    def _finger_targets(self, action):
        if self.legacy_dim is None:
            # self.targets 在单独复位时也会更新，杜绝上一回合的关节指令残留。
            return finger_angles(action[:, 6:], self.targets[:, self.fingers],
                                 self.channels, self.minus, self.plus)
        if self.legacy_dim != 53:
            return super()._finger_targets(action)
        # 每行六个独立目标。按关节顺序展开到 16 列，再在对应角度锚点之间连续插值。
        self.grip_target.copy_(absolute_grip(self.grip_target, action[:, 6:]))
        return hand_angles(self.grip_target, self.channels, self.anchors)

    def _grip_command(self, action):
        command = absolute_grip if self.legacy_dim == 43 else incremental_grip
        self.grip_target.copy_(command(self.grip_target, action[:, 6]))
        # 父类插值器用 -1、0、1 表示自然、张开、捏合。
        return 2 * self.grip_target[:, None] - 1

    def _released(self, action):
        # 放置还需父类验证手指无接触、方块完整入盒且静止至少 0.25 秒。
        if self.legacy_dim is None:
            # 独立关节控制没有统一开度。由父类用两指与物体的实际接触力判定释放。
            return True
        return hand_released(self.grip_target) if self.legacy_dim == 53 else self.grip_target <= .575

    def _observation(self, state, pads, clearance, rows=slice(None)):
        """整批仿真和局部复位共用一个编码器，rows 只索引环境内部的持久变量。"""
        cube = state["cube"]
        if self.legacy_dim is None:
            return joint_observation(
                arm_q=state["q"][:, self.arm], arm_dq=state["dq"][:, self.arm],
                hand_q=state["q"][:, self.fingers], hand_dq=state["dq"][:, self.fingers],
                palm_wxyz=state["palm_quat"][:, self.xyz_to_w], cube_delta=cube - state["palm"],
                cube_wxyz=state["cube_quat"][:, self.xyz_to_w], velocity=state["velocity"][:, :3],
                clearance=clearance, last_action=self.last_action[rows],
                release_delta=self.release_target[rows] - cube,
                phase_code=self.phase[rows, None] == self.phase_ids[:3],
            )
        # 旧网络始终只读取食指和拇指。四指数据仍用于新版环境判定。
        pads = pads[:, :2]
        if self.legacy_dim in (43, 53):
            # state 与 pads 本身已按局部复位行筛选。只有环境持久变量需要再按 rows 取值。
            return normalized_observation(
                arm_q=state["q"][:, self.arm], arm_dq=state["dq"][:, self.arm],
                palm_wxyz=state["palm_quat"][:, self.xyz_to_w], grip=self.grip_target[rows],
                pad_delta=pad_errors(pads, cube), velocity=state["velocity"][:, :3],
                clearance=clearance, finger_force=state["force"][:, :2], table_peak=self.table_peak[rows],
                last_action=self.last_action[rows], phase_code=self.phase[rows, None] == self.phase_ids[:3],
                release_delta=self.release_target[rows] - cube,
            )
        # 原始 93/99 维模型按历史顺序读取未缩放状态。
        error = cube - state["palm"] - rotate(state["palm_quat"], self.pinch)
        # torch.cat 沿列拼接，每一行都是同一台机器人的完整观测。
        return torch.cat((
            state["q"], state["dq"], state["palm"], state["palm_quat"][:, self.xyz_to_w],
            cube - state["palm"], state["cube_quat"][:, self.xyz_to_w],
            cube - self.bin_position[rows], state["velocity"], state["force"][:, :2], self.last_action[rows],
            self.lifted[rows, None], (self.settled_steps[rows, None] * self.dt / .25).clamp(max=1),
            1. - self.steps[rows, None] / self.max_steps, self.phase[rows, None] == self.phase_ids,
            self.grip_target[rows, None], error, self.release_target[rows] - cube,
            self.earned_pinch[rows, None], self.best_lift[rows, None],
            (self.contact_steps[rows, None] / self.course.HOLD_STEPS).clamp(max=1),
            pad_errors(pads, cube),
        ), dim=1)[:, :self.legacy_dim]

    def reset(self):
        """只在启动时采集静态姿势。直接设置各自关节角，没有执行路点间的运动。"""
        self.initial_obs = self.home.new_empty((self.num_envs, self.observation_dim))
        self.reset_joints = torch.empty_like(self.home)
        self.reset_cube_pose = torch.empty_like(self.start_pose)
        self.starts = []
        pads = []
        poses = ("home", "approach_mid") if self.course.home_fraction < 1 else ("home",)
        cube_pose = self.start_pose
        for pose in poses:
            q = self.home.clone()
            q[:, self.arm] = self.tensor(self.waypoints[pose])
            if pose != "home":
                q[:, self.fingers] = self.open
            self._write_state(self.ids, q, cube_pose)
            self.targets.copy_(q)
            # 在同一姿势落稳后测量手掌和方块，不能在写入关节的同一瞬间读连杆位置。
            for _ in range(25):
                self.targets[:, self.arm] = self._compensate(q[:, self.arm], self.ids.long())
                self._set_targets(self.ids)
                self._advance()
            state = self._state()
            if pose == "home":
                # 附近练习沿用桌上已经落稳的方块。
                cube_pose = self.cube.get_transforms()[self.cube_rows].clone()
                self.rest_height = state["cube"][:, 2].clone()
            pads.append(self._finger_pads())
            self.starts.append((state["q"], self.targets.clone(), state["cube"], state["cube_quat"],
                                state["palm"], state["palm_quat"], q[:, self.arm],
                                torch.full_like(self.rest_height, 0. if pose == "home" else .5)))
        self.start_pads = torch.stack(pads)
        self.starts = tuple(torch.stack(items) for items in zip(*self.starts))
        self.reset_done(torch.ones_like(self.lifted))
        return self.initial_obs.clone()

    def _reset_span(self, start):
        return .025 if self.randomize else .01 * start[:, None]

    def reset_done(self, done, *, first=False):
        """局部复位。使用环境局部坐标共享快照，写回时才加上各自的世界原点。"""
        rows = done.nonzero(as_tuple=True)[0]
        if not rows.numel():
            return
        start = self.course.sample(rows)
        self.start_id[rows] = start
        q, targets, cube, quat, palm, palm_quat, arm_goal, grip = (
            field[start, rows] for field in self.starts
        )
        # 近处练习时稍微改变相对位置。标准起点的方块只在显式随机评估时偏移。
        if self.course.enabled or self.randomize:
            span = self._reset_span(start)
            cube[:, :2] += torch.empty_like(cube[:, :2]).uniform_(-1., 1.) * span
        self.reset_joints[rows] = q
        self.reset_cube_pose[rows] = torch.cat((cube + self.origins[rows], quat), dim=1)
        ids = rows.int()
        self._write_state(ids, self.reset_joints, self.reset_cube_pose)
        self.targets[rows] = targets
        self._set_targets(ids)
        self.arm_goal[rows] = arm_goal
        if self.legacy_dim == 53:
            self.grip_target[rows] = initial_hand(grip, targets[:, self.fingers[0]])
        elif self.legacy_dim:
            self.grip_target[rows] = grip
        self.steps[rows] = self.settled_steps[rows] = self.contact_steps[rows] = 0
        self.earned_pinch[rows] = self.lifted[rows] = self.grasped[rows] = False
        self.best_hold[rows] = self.best_lift[rows] = self.lost_steps[rows] = 0
        self.last_action[rows] = self.phase[rows] = 0
        self.air_steps[rows] = self.best_clearance[rows] = 0
        # 写入关节后，物理引擎要等下一步才刷新连杆位置。初始观测使用快照中的指腹。
        self.support_steps[rows] = 0
        self.table_peak[rows] = 0  # 新回合不能读到上回合的撞桌力。
        pads = self.start_pads[start, rows]
        self.clearance_history[rows] = 0.
        self.loss_armed[rows] = self.release_paid[rows] = self.was_touching[rows] = False
        self.best_target_distance[rows] = 0.
        # 重建初始观测，速度、接触与上一动作都为零。这里只写结束行，其他副本继续运动。
        self.initial_obs[rows] = self._observation({
            "q": q, "dq": torch.zeros_like(q), "palm": palm, "palm_quat": palm_quat,
            "cube": cube, "cube_quat": quat, "velocity": q.new_zeros((len(rows), 6)),
            "force": q.new_zeros((len(rows), len(self.contact_fingers))),
        }, pads, self._clearance(cube, quat), rows)

    def _clearance(self, cube, quat):
        # 将方块三个局部轴投影到世界 Z 上，旋转时也能得到最低点。观测与奖励共用。
        axes = rotate(quat[:, None], self.axes)
        extent_z = CUBE_HALF_SIZE * axes[:, :, 2].abs().sum(dim=1)
        return cube[:, 2] - extent_z - TABLE_TOP_Z

    def _finish_step(self, action):
        """一个回合最多走过抓取、抬升、放置三个阶段，期间不更换策略或写入机器人姿态。"""
        state = self._state()
        self.steps += 1
        phase = self.phase.clone()
        # 只有手与方块的双指相向接触有效。若手同时压住桌板，连续计时从零开始。
        penalty, supported, self.support_steps = table_contact(self.table_peak, self.support_steps)
        pinch = opposing_contact(state["force"], state["force_vectors"])
        contact = pinch & ~supported
        self.contact_steps = torch.where(contact, self.contact_steps + 1, 0)
        self.lost_steps = torch.where(contact, 0, self.lost_steps + 1)

        # 抓取。每次只奖励刷新连续接触纪录的部分，松开再抓不能重复领奖。
        pads = self._finger_pads()
        distance, pair_max = pad_pair(pads, state["cube"])
        reach = reach_reward(state["palm"], state["cube"], distance)
        lost, self.loss_armed = lost_event(self.loss_armed, self.contact_steps, self.lost_steps)
        hold_gain = (self.contact_steps.clamp(max=10) - self.best_hold).clamp_min(0)
        self.best_hold += hold_gain
        # 旋转后的三个局部基向量投影到世界 Z 轴，求绝对值之和乘半边长。
        # 这样即使方块倾斜，只要还有一个角贴着桌面，净空就约为零。
        clearance = self._clearance(state["cube"], state["cube_quat"])
        self.air_steps, verified = grasp_progress(self.contact_steps, self.air_steps, clearance)
        clearance_gain, self.clearance_history = clearance_record(
            clearance, contact, self.clearance_history, self.best_clearance,
        )
        self.best_clearance += clearance_gain
        caught = (phase == 0) & verified
        self.earned_pinch |= caught
        self.grasped = self.earned_pinch & contact

        # 抓取关的净空与抬升关的中心高度分开记录。过关时建立基线，避免第一厘米重复得分。
        height = state["cube"][:, 2] - self.rest_height
        lifting = (phase == 1) & contact
        self.best_lift = torch.where(caught, height.clamp(self.course.CLEARANCE, self.course.HEIGHT),
                                     self.best_lift)
        lift_gain = (height.clamp(max=self.course.HEIGHT) - self.best_lift).clamp_min(0.) * lifting
        self.best_lift += lift_gain
        raised = lifting & (height >= self.course.HEIGHT)
        self.lifted |= raised

        # 抬升前推向盒子不会产生搬运分。脱手时仍更新纪录，重新接触不能补领自由落体的进展。
        distance = (state["cube"] - self.release_target).norm(dim=1)
        self.best_target_distance = torch.where(raised, distance, self.best_target_distance)
        carry_gain, self.best_target_distance = record_progress(distance, self.best_target_distance)
        placed = released = torch.zeros_like(contact)
        if self.course.level == 2:
            offset = state["cube"] - self.bin_position
            touching = (state["force"] > .05).any(dim=1)
            # 旋转方块的包围盒要完整落在盒口内，不能只看中心坐标。
            extent = rotate(state["cube_quat"][:, None], self.axes).abs().sum(dim=1) * CUBE_HALF_SIZE
            released = (phase == 2) & release_event(
                self.was_touching, touching, self.lost_steps, self.release_paid,
                offset, extent, self.bin_half_xy, BIN_RIM_Z,
            )
            self.release_paid |= released
            self.was_touching = touching
            placed, _ = self._placement_status(state, offset, action)
        # 允许短暂接触噪声。放置时允许松手和自由下落，掉回桌面则失败。
        failed = ((state["cube"][:, 2] < TABLE_TOP_Z - .04)
                  | ((phase == 1) & (self.lost_steps >= 3))
                  | ((phase == 2) & ~contact & (height < .008))) & ~placed
        passed = (caught, raised, placed)[self.course.level] & ~failed
        terminated = passed | failed
        truncated = (self.steps >= self.max_steps) & ~terminated
        terms = stage_rewards(
            phase=phase, reach_reward=reach, hold_gain=hold_gain, clearance_gain=clearance_gain,
            lift_gain=lift_gain, lost=lost, contact=contact, carry_gain=carry_gain,
            released=released, caught=caught,
            raised=raised, placed=placed, failed=failed, arm_dq=state["dq"][:, self.arm],
            finger_dq=state["dq"][:, self.fingers],
        )
        terms["table_collision"] = penalty
        # 在终止帧停留在当前关。只有更高课程才继续执行另一个阶段。
        self.phase = (phase + caught.long() + raised.long()).clamp(max=self.course.level)
        self.last_action.copy_(action)
        info = {"phase": phase, "grasped": self.grasped, "lifted": self.lifted, "success": placed,
                "passed": passed, "rewards": terms, "table_peak_n": self.table_peak,
                "table_supported": supported, "blocked_pinch": pinch & supported,
                "pad_max_distance": pair_max,
                "pinch_contact": contact, "grasp_clearance": self.best_clearance.clone()}
        return self._observation(state, pads, clearance), sum(terms.values()), terminated, truncated, info

    def course_state(self):
        return dict(level=self.course.level, attempts=self.course.attempts,
                    passes=self.course.passes, enabled=self.course.enabled)

    def restore_course(self, saved):
        if saved["enabled"] != self.course.enabled:
            raise ValueError("续训时请保持 --no-curriculum 设置一致。")
        self.course.level = saved["level"]
        self.course.attempts = saved["attempts"]
        self.course.passes = saved["passes"]
