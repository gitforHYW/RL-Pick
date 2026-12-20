"""同一 PhysX 场景中的并行抓放。每个张量的第一维对应一个环境。"""

import json
import math

import omni.physics.tensors as tensors
import omni.usd
import torch
from isaacsim.core.api import World
from isaacsim.core.cloner import GridCloner
from pxr import PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics

from rlpick.envs.pick_place_env import (
    BIN_FLOOR_Z, BIN_INNER_HALF_XY, BIN_RIM_Z, CARRY_TARGET, CUBE_HALF_SIZE,
    DENSE_SCALE, GRASP_ROTATION, PHASES, PINCH_IN_PALM, PLAN_PATH, PickPlaceEnv,
)
from rlpick.sim.constrained_ik import bounded_ik
from rlpick.sim.robot_control import ARM_JOINTS, FINGER_JOINTS
from rlpick.sim.scene import ARM_HOME, BIN_POSITION, CUBE_START, TABLE_TOP_Z, author_pick_place


# 顺序对应规划轨迹中的五个快照。回放默认只用原位起点。
STARTS = ("home", "near", "aligned", "held", "lifted")


class ParallelPickPlaceEnv:
    use_bounded_ik = False  # 旧任务保留历史控制方式。
    contact_fingers = ("index", "thumb")  # 旧任务仍然只创建两个传感器组。
    placement_reward, drop_penalty = 50., -10.
    action_dim = PickPlaceEnv.action_dim
    observation_dim = PickPlaceEnv.observation_dim

    def __init__(self, num_envs: int, *, max_steps: int, render: bool, device: torch.device,
                 curriculum: bool = False, grasp_plan: str = "side", lift_only: bool = False,
                 approach_lift: bool = False, simple_lift_reward: bool = False, align_only: bool = False,
                 full_task: bool = False, self_curriculum: bool = False):
        self.top_grasp = grasp_plan == "top"
        if align_only and (not lift_only or approach_lift or curriculum):
            raise ValueError("自主对准需要使用俯抓控制，从自然起点训练。")
        if approach_lift and not lift_only:
            raise ValueError("接近和抬升训练需要启用抬升任务。")
        if lift_only and not self.top_grasp:
            raise ValueError("抓取抬升练习需要使用俯抓方案。")
        self.lift_only = lift_only
        self.approach_lift = approach_lift
        self.align_only = align_only
        if full_task and (not lift_only or align_only or approach_lift or curriculum or simple_lift_reward):
            raise ValueError("完整任务使用俯抓控制，从自然起点连续完成整个回合。")
        self.full_task = full_task
        if self_curriculum and not full_task:
            raise ValueError("自主课程只用于完整任务。")
        self.self_curriculum = self_curriculum
        if simple_lift_reward and (not lift_only or approach_lift):
            raise ValueError("精简抬升奖励用于从已对准起步的抬升练习。")
        self.simple_lift_reward = simple_lift_reward
        self.curriculum = curriculum
        self.home_fraction = 1 / len(STARTS) if curriculum else 1.0
        self.num_envs = num_envs
        self.max_steps = max_steps
        self.render = render
        self.device = device
        self.physics_dt = 1 / 120
        self.dt = 4 * self.physics_dt
        physics_path = "/World/PhysicsScene"
        self.world = World(
            physics_dt=self.physics_dt, rendering_dt=1 / 60, stage_units_in_meters=1.0,
            backend="torch", device=str(device), physics_prim_path=physics_path,
        )
        if device.type == "cuda":
            # 多个 Allegro 手和桌面会扩大接触对缓存。按副本数预留空间，避免 PhysX 丢失碰撞对。
            physics = self.world.get_physics_context()
            physics.set_gpu_found_lost_aggregate_pairs_capacity(max(2**16, num_envs * 128))
            physics.set_gpu_total_aggregate_pairs_capacity(max(2**15, num_envs * 64))
        # reset() 完成物理注册后才创建张量视图。碰撞分组确保不同副本相互隔离。
        stage = omni.usd.get_context().get_stage()
        cloner = GridCloner(spacing=2.0, stage=stage)
        cloner.define_base_env("/World/envs")
        paths = cloner.generate_paths("/World/envs/env", num_envs)
        UsdGeom.Xform.Define(stage, paths[0])
        robot_path, cube_path = author_pick_place(stage, paths[0])
        path = PLAN_PATH.with_name("pick_place_top_grasp_waypoints.json") if self.top_grasp else PLAN_PATH
        plan = json.loads(path.read_text(encoding="utf-8"))
        self.waypoints = plan["arm_waypoints_rad"]
        sensors = {name: [] for name in self.contact_fingers}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_path)):
            name = prim.GetName()
            if name in FINGER_JOINTS:
                drive = UsdPhysics.DriveAPI(prim, "angular")
                # USD 角度驱动增益以度为单位，PhysX 张量接口使用弧度。
                drive.GetStiffnessAttr().Set(math.radians(plan["finger_drive"]["stiffness"]))
                drive.GetDampingAttr().Set(math.radians(plan["finger_drive"]["damping"]))
            for finger, links in sensors.items():
                if name.startswith(f"{finger}_link_") and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    links.append(str(prim.GetPath())[len(paths[0]):])
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0)
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(cube_path)).CreateThresholdAttr().Set(0)
        self._prepare_table_contacts(stage, paths[0], robot_path)
        origins = cloner.clone(paths[0], paths, replicate_physics=num_envs > 1)
        self._configure_boxes(stage, paths)
        cloner.filter_collisions(physics_path, "/World/CollisionGroups", paths)
        if render:
            light = UsdLux.DomeLight.Define(stage, "/World/FillLight")
            light.CreateIntensityAttr(450.0)

        self.world.reset()
        self.sim = tensors.create_simulation_view("torch")
        prefix = "/World/envs/env_*"
        self.robot = self.sim.create_articulation_view(f"{prefix}/PiPERAllegro/Arm/root_joint")
        self.cube = self.sim.create_rigid_body_view(f"{prefix}/CubePlacement/DexCube")
        # 以关节树视图的实际行序为准。PhysX 可以按不同顺序组织关节树、刚体和传感器。
        def env_path(path):
            return "/".join(path.split("/")[:4])

        robot_order = [env_path(path) for path in self.robot.prim_paths]
        cube_rows = {env_path(path): i for i, path in enumerate(self.cube.prim_paths)}
        if len(robot_order) != num_envs or len(cube_rows) != num_envs:
            raise RuntimeError("并行场景中的机器人或方块数量不匹配。")
        self.cube_rows = self.tensor([cube_rows[path] for path in robot_order], torch.long)
        origin_by_path = dict(zip(paths, origins))
        self.origins = self.tensor([origin_by_path[path] for path in robot_order])
        self.contacts = []
        for links in sensors.values():
            if not links:
                raise RuntimeError("抓取接触视图缺少手指刚体。")
            sensor_paths = [path + link for path in robot_order for link in links]
            filters = [[path + "/CubePlacement/DexCube"] for path in robot_order for _ in links]
            view = self.sim.create_rigid_contact_view(sensor_paths, filters)
            rows = {path: index for index, path in enumerate(view.sensor_paths)}
            order = self.tensor([rows[path] for path in sensor_paths], torch.long)
            self.contacts.append((view, order))

        meta = self.robot.shared_metatype
        self.arm = [meta.dof_names.index(name) for name in ARM_JOINTS]
        self.fingers = [meta.dof_names.index(name) for name in FINGER_JOINTS]
        self.palm = meta.link_names.index("palm_link")
        if self.robot.get_jacobians().shape[1:] != (len(meta.link_names) - 1, 6, len(meta.dof_names)):
            raise RuntimeError("并行逆运动学要求固定基座机器人。")
        self.limits = self.robot.get_dof_limits().to(device)
        self.stiffness = self.robot.get_dof_stiffnesses().to(device)[:, self.arm].contiguous()
        if (self.stiffness <= 0).any():
            raise RuntimeError("机械臂关节位置驱动刚度必须为正。")
        self.open = self.tensor(plan["finger_targets_rad"]["opened"])
        self.closed = self.tensor(plan["finger_targets_rad"]["closed"])
        self.neutral = self.tensor(plan["finger_targets_rad"].get("neutral", plan["finger_targets_rad"]["opened"]))
        # 俯抓动作 -1 保持自然手形，0 张手准备，+1 捏合。旧策略保持原来的动作含义。
        self.open_action = 0.0 if self.top_grasp else -1.0
        self.home = torch.zeros((num_envs, len(meta.dof_names)), device=device)
        self.home[:, self.arm] = self.tensor(self.waypoints[plan["start_waypoint"]] if self.top_grasp else ARM_HOME)
        self.home[:, self.fingers] = self.neutral
        self.ids = torch.arange(num_envs, device=device, dtype=torch.int32)
        # PhysX 原生四元数为 xyzw，保留策略观测约定的 wxyz。
        self.xyz_to_w = [3, 0, 1, 2]
        self.bin_position = self.tensor(BIN_POSITION)
        self.carry_target = self.tensor(CARRY_TARGET.tolist())
        # 俯抓参考来自 grasp 路点的正运动学和桌上方块的中心。
        reference = plan.get("grasp_reference", {})
        self.pinch = self.tensor(reference.get("cube_center_in_palm_m", PINCH_IN_PALM.tolist()))
        self.reference = self.tensor(reference.get("palm_quaternion_xyzw", GRASP_ROTATION.as_quat().tolist()))
        self.bin_half_xy = self.tensor(BIN_INNER_HALF_XY.tolist())
        self.start_pose = torch.cat((self.origins + self.tensor(CUBE_START),
                                     self.tensor([0, 0, 0, 1]).expand(num_envs, 4)), dim=1)
        self.action_scale = self.tensor([.012, .012, .012, .08, .08, .08])
        self.ik_weight = self.tensor([1, 1, 1, .2, .2, .2])
        self.ik_damping = torch.eye(6, device=device) * .03**2
        self.axes = torch.eye(3, device=device)[None]
        self.phase_ids = torch.arange(len(PHASES), device=device)
        self.steps = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.settled_steps = torch.zeros_like(self.steps)
        self.phase = torch.zeros_like(self.steps)
        self.start_id = torch.zeros_like(self.steps)
        self.contact_steps = torch.zeros_like(self.steps)
        self.previous_distance = torch.zeros(num_envs, device=device)
        self.previous_bin_distance = torch.zeros_like(self.previous_distance)
        self.lifted = torch.zeros_like(self.steps, dtype=torch.bool)
        self.grasped = torch.zeros_like(self.lifted)
        self.last_action = torch.zeros((num_envs, self.action_dim), device=device)
        self.last_action[:, 6] = -1
        self.targets = self.home.clone()
        if self.lift_only:
            # 对准后需要微调。降低单步增量，避免探索时一下离开方块。
            self.action_scale = self.tensor([.003, .003, .004, .025, .025, .025])
            self.arm_goal = self.home[:, self.arm].clone()
            self.earned_pinch = torch.zeros_like(self.grasped)
            self.best_lift = torch.zeros_like(self.previous_distance)
        if self.approach_lift or self.align_only or self.full_task:
            # 世界坐标下，俯抓手掌原点指向方块中心的偏移。
            self.pinch_world = rotate(self.reference, self.pinch)
            self.aligned_once = torch.zeros_like(self.grasped)
            self.previous_approach_error = torch.zeros_like(self.previous_distance)
        if self.align_only or self.full_task:
            self.initial_cube = torch.zeros_like(self.origins)
        if self.full_task:
            self.previous_transport_distance = torch.zeros_like(self.previous_distance)
            self.release_target = self.bin_position + self.tensor([0, 0, BIN_RIM_Z + CUBE_HALF_SIZE + .014])

    def _configure_boxes(self, stage, paths):
        """子类可在 PhysX 注册前为各副本设置静态盒子位置。"""

    def _grip_command(self, action):
        return action[:, 6:]

    def _released(self, action):
        return action[:, 6] <= (.15 if self.top_grasp else -.5)

    def frame_camera(self):
        from isaacsim.core.utils.viewports import set_camera_view

        # 环境越多镜头越远，保证打开窗口时能看到网格。
        radius = max(1.0, self.num_envs**0.5)
        set_camera_view(eye=[1.15 * radius, -0.95 * radius, 0.80 * radius], target=[0.26, 0.0, 0.10])

    def tensor(self, values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    def _compensate(self, arm_targets, indices):
        gravity = self.robot.get_gravity_compensation_forces()[:, self.arm]
        return arm_targets + (gravity[indices] / self.stiffness[indices]).clamp(-0.1, 0.1)

    def _set_targets(self, indices):
        self.targets.clamp_(self.limits[..., 0], self.limits[..., 1])
        self.robot.set_dof_position_targets(self.targets, indices)

    def _write_state(self, indices, joints, cube_pose):
        # PhysX 接受完整张量和需要写入的行号。被选中以外的机器人继续原来的回合。
        self.robot.set_dof_positions(joints, indices)
        self.robot.set_dof_velocities(torch.zeros_like(joints), indices)
        cube_indices = self.cube_rows[indices.long()].to(torch.int32)
        transforms = torch.empty_like(cube_pose)
        transforms[self.cube_rows] = cube_pose
        self.cube.set_transforms(transforms, cube_indices)
        self.cube.set_velocities(torch.zeros((self.num_envs, 6), device=self.device), cube_indices)

    def reset(self):
        self.steps.zero_()
        self.settled_steps.zero_()
        self.phase.zero_()
        self.lifted.zero_()
        self.grasped.zero_()
        self.last_action.zero_()
        self.last_action[:, 6] = -1
        self.targets.copy_(self.home)
        self._write_state(self.ids, self.home, self.start_pose)
        for _ in range(25):
            self.targets[:, self.arm] = self._compensate(self.home[:, self.arm], self.ids.long())
            self._set_targets(self.ids)
            self._advance()
        # 只在启动时统一落稳。以后局部重置恢复这里保存的姿态，不向其他环境插入物理步。
        state = self._state()
        self.rest_height = state["cube"][:, 2].clone()
        self.snapshots = []
        if self.self_curriculum:
            # 缓存只接收同一个策略在真实回合里到达的状态，不执行规划轨迹。
            self.visits = torch.zeros((2, self.num_envs), dtype=torch.bool, device=self.device)
            self.visited_joints = self.home.new_empty((2, *self.home.shape))
            self.visited_targets = torch.empty_like(self.visited_joints)
            self.visited_cube = self.start_pose.new_empty((2, *self.start_pose.shape))
            self.visited_obs = self.home.new_empty((2, self.num_envs, self.observation_dim))
        self._capture_start(state, phase=0, grip=-1)
        if (self.curriculum or self.lift_only) and not (self.align_only or self.full_task):
            self._prepare_curriculum()
        # 第一次按环境编号均分，后续回合按训练进度随机抽取。
        self.initial_obs = torch.empty((self.num_envs, self.observation_dim), device=self.device)
        self.reset_done(torch.ones_like(self.lifted), first=True)
        return self.initial_obs.clone()

    def _capture_start(self, state, phase, grip):
        """保存每个副本自身的物理状态，保留真实的手指受力和关节位置。"""
        self.phase.fill_(phase)
        self.last_action[:, 6] = grip
        # 恢复时速度清零，观测必须与恢复的物理状态一致。
        state["dq"].zero_()
        state["velocity"].zero_()
        self.snapshots.append((
            state["q"].clone(), self.targets.clone(), self.cube.get_transforms()[self.cube_rows].clone(),
            self._observation(state), self._distance(state),
        ))

    def _prepare_curriculum(self):
        """启动时只执行一次规划轨迹。所有环境同时运动，用物理接触建立夹持。"""
        def drive(angles, fingers, ticks):
            self.targets[:, self.fingers] = fingers
            for tick in range(ticks):
                if tick % 6 == 0:
                    self.targets[:, self.arm] = self._compensate(angles, self.ids.long())
                    self._set_targets(self.ids)
                self.world.step(render=False)

        start = self.home[:, self.arm]
        if self.top_grasp:
            # 复现演示的准备动作，在远离桌面的位置调整手指，避免依赖抓取手形起步。
            end = self.tensor(self.waypoints["carry_start"]).expand(self.num_envs, -1)
            for index in range(1, 37):
                drive(torch.lerp(start, end, index / 36), self.neutral, 4)
            start = end
            for index in range(1, 15):
                drive(start, torch.lerp(self.neutral, self.open, index / 14), 5)
        for name, samples in (("pregrasp", 32), ("approach_mid", 15), ("approach_low", 12), ("grasp", 10)):
            end = self.tensor(self.waypoints[name]).expand(self.num_envs, -1)
            for index in range(1, samples + 1):
                drive(torch.lerp(start, end, index / samples), self.open, 4)
            start = end
            if name == "approach_mid":
                # 近距离起点约在方块上方 5 cm，仍需要策略完成最后一段接近。
                self._capture_start(self._state(), phase=0, grip=self.open_action)
        drive(start, self.open, 24)
        self._capture_start(self._state(), phase=1, grip=self.open_action)
        if self.lift_only:
            # 练习总是从张手对准开始。夹紧和抬起由策略在回合内完成。
            return
        for index in range(1, 22):
            drive(start, torch.lerp(self.open, self.closed, index / 21), 5)
        drive(start, self.closed, 50)
        held = self._state()
        if not self._pinch_contact(held).all():
            raise RuntimeError("课程初始化未能在所有副本建立有效夹持，请检查手指驱动与方块位置。")
        self._capture_start(held, phase=1, grip=1)

        # 沿经过实测的关节路点提起方块。依靠真实接触和摩擦建立搬运起点。
        for name, samples in (("lift_low", 20), ("lift", 16), ("carry_start", 12)):
            end = self.tensor(self.waypoints[name]).expand(self.num_envs, -1)
            for index in range(1, samples + 1):
                drive(torch.lerp(start, end, index / samples), self.closed, 4)
            start = end
        raised = self._state()
        valid = self._pinch_contact(raised) & (raised["cube"][:, 2] - self.rest_height >= .10)
        if not valid.all():
            raise RuntimeError(f"搬运快照有 {(~valid).sum().item()} 个副本未夹稳并抬高 10 cm。")
        # 观测中的抬升标志和阶段必须与恢复后的物理状态一致。
        self.lifted.fill_(True)
        self._capture_start(raised, phase=2, grip=1)

    def reset_done(self, done, *, first=False):
        indices = done.nonzero(as_tuple=True)[0]
        if not indices.numel():
            return
        # 只在有回合结束时读快照，避免复位一个环境时推进其他副本。
        if self.align_only or self.full_task:
            self.start_id[indices] = 0
        elif self.approach_lift:
            if self.curriculum:
                # 固定保留近距离起点和已对准起点，避免接近阶段的失败冲掉抓取经验。
                sample = torch.rand(indices.shape, device=self.device)
                self.start_id[indices] = torch.where(sample < .55, 0, torch.where(sample < .80, 1, 2))
            else:
                self.start_id[indices] = 0
        elif self.lift_only:
            self.start_id[indices] = STARTS.index("aligned")
        elif first:
            self.start_id[indices] = indices % len(self.snapshots)
        elif self.curriculum:
            sample = torch.rand(indices.shape, device=self.device)
            assisted = torch.randint(1, len(STARTS), indices.shape, device=self.device)
            self.start_id[indices] = torch.where(sample < self.home_fraction, 0, assisted)
        if first:
            # 每个张量维度是 [起点, 环境, ...]，按两列索引直接取出匹配的行。
            self.snapshots = tuple(torch.stack(items) for items in zip(*self.snapshots))
            self.reset_joints = torch.empty_like(self.home)
            self.reset_cube_pose = torch.empty_like(self.start_pose)
        start = self.start_id[indices]
        joints, targets, cubes, observations, distances = self.snapshots
        self.reset_joints[indices] = joints[start, indices]
        self.reset_cube_pose[indices] = cubes[start, indices]
        # 每个回合从自己的起点重新计算水平距离，避免复位跳变产生虚假的搬运分。
        local_xy = self.reset_cube_pose[indices, :2] - self.origins[indices, :2]
        self.previous_bin_distance[indices] = (local_xy - self.bin_position[:2]).norm(dim=1)
        self.initial_obs[indices] = observations[start, indices]
        self.previous_distance[indices] = distances[start, indices]
        if self.self_curriculum:
            # 未见过对应状态的副本回到自然起点。每个副本只复用自己采到的状态。
            draw = torch.rand(indices.shape, device=self.device)
            reuse_lift = (draw < .15) & self.visits[1, indices]
            reuse_align = (draw < .55) & ~reuse_lift & self.visits[0, indices]
            selected = reuse_lift | reuse_align
            rows = indices[selected]
            kind = reuse_lift[selected].long()
            self.start_id[rows] = torch.where(kind == 1, STARTS.index("lifted"), STARTS.index("aligned"))
            self.reset_joints[rows] = self.visited_joints[kind, rows]
            self.reset_cube_pose[rows] = self.visited_cube[kind, rows]
            self.initial_obs[rows] = self.visited_obs[kind, rows]
            start = self.start_id[indices]
        ids = indices.to(torch.int32)
        self._write_state(ids, self.reset_joints, self.reset_cube_pose)
        self.targets[indices] = targets[0, indices] if self.self_curriculum else targets[start, indices]
        if self.self_curriculum:
            self.targets[rows] = self.visited_targets[kind, rows]
        self._set_targets(ids)
        if self.lift_only:
            # 课程快照中的驱动目标包含重力补偿，持久目标只保存关节角指令。
            q = self.reset_joints[indices][:, self.arm]
            self.arm_goal[indices] = self.targets[indices][:, self.arm] - (self._compensate(q, indices) - q)
            self.earned_pinch[indices] = False
            self.best_lift[indices] = 0
        if self.approach_lift or self.align_only or self.full_task:
            self.aligned_once[indices] = start == STARTS.index("aligned")
            # 复位后 PhysX 直到下一步才刷新连杆状态。从快照中的观测设置奖励参考。
            obs = self.initial_obs[indices]
            quat = obs[:, [48, 49, 50, 47]]
            if self.align_only or self.full_task:
                self.initial_cube[indices] = obs[:, 44:47] + obs[:, 51:54]
                self.previous_approach_error[indices] = self._align_error(obs[:, 51:54], quat)
            else:
                self.previous_approach_error[indices] = self._approach_error(obs[:, 51:54], quat)
            if self.full_task:
                cube_now = self.reset_cube_pose[indices, :3] - self.origins[indices]
                self.previous_transport_distance[indices] = (cube_now - self.release_target).norm(dim=1)
        self.steps[indices] = 0
        self.settled_steps[indices] = 0
        raised = start == STARTS.index("lifted")
        self.phase[indices] = (start >= 2).long() + raised.long()
        self.lifted[indices] = raised
        self.grasped[indices] = raised
        if self.self_curriculum:
            self.earned_pinch[indices] = raised
            self.best_lift[indices] = .10 * raised
        # 已抬高的快照在规划过程中持续接触。下一步任一手指失去接触就会清零。
        self.contact_steps[indices] = raised.long() * 3
        self.last_action[indices] = 0
        self.last_action[indices, 6] = torch.where(start >= 3, 1.0, torch.where(start == 0, -1.0, self.open_action))
        if self.self_curriculum:
            self.last_action[rows] = self.initial_obs[rows, 69:76]

    def _distance(self, state):
        # 夹持中心随手掌旋转，不能直接拿手掌原点当作抓取点。
        return (state["cube"] - state["palm"] - rotate(state["palm_quat"], self.pinch)).norm(dim=1)

    def _prepare_table_contacts(self, stage, root, robot_path):
        """需要桌面受力的子类在复制场景之前注册接触报告。"""

    def _sample_table_contacts(self, index):
        """子类可以逐物理步记录冲击力。"""

    def _advance(self):
        for index in range(4):
            self.world.step(render=False, update_fabric=self.render and index == 3)
            self._sample_table_contacts(index)
        if self.render:
            self.world.render()

    def _state(self):
        links = self.robot.get_link_transforms()[:, self.palm]
        cube = self.cube.get_transforms()[self.cube_rows]
        velocity = self.cube.get_velocities()[self.cube_rows]
        # 保留力的方向。每根手指用受力最大的连杆，避免把不同连杆的力混成一个方向。
        link_forces = torch.stack([
            view.get_contact_force_matrix(dt=self.physics_dt)[order].reshape(self.num_envs, -1, 3)
            for view, order in self.contacts
        ], dim=1)
        magnitudes = link_forces.norm(dim=-1)
        force, strongest = magnitudes.max(dim=2)
        force_vectors = link_forces.gather(2, strongest[:, :, None, None].expand(-1, -1, 1, 3)).squeeze(2)
        return {
            "q": self.robot.get_dof_positions().clone(),
            "dq": self.robot.get_dof_velocities().clone(),
            "palm": links[:, :3] - self.origins,
            "palm_quat": links[:, 3:].clone(),
            "cube": cube[:, :3] - self.origins,
            "cube_quat": cube[:, 3:],
            "velocity": velocity,
            "force": force,
            "force_vectors": force_vectors,
        }

    def _pinch_contact(self, state):
        """区分相向夹持和相邻面的双指接触。"""
        touching = (state["force"] > .05).all(dim=1)
        if not self.top_grasp:
            return touching
        # 内积除以两股力的大小得到夹角余弦。相邻面约为 0，相向夹持接近 -1。
        forces = state["force_vectors"]
        cosine = (forces[:, 0] * forces[:, 1]).sum(dim=1) / state["force"].prod(dim=1).clamp(min=1e-8)
        return touching & (cosine <= -.70)

    def _observation(self, state):
        return torch.cat((
            state["q"], state["dq"], state["palm"], state["palm_quat"][:, self.xyz_to_w],
            state["cube"] - state["palm"], state["cube_quat"][:, self.xyz_to_w],
            state["cube"] - self.bin_position, state["velocity"], state["force"], self.last_action,
            self.lifted[:, None], (self.settled_steps * self.dt / .25).clamp(max=1)[:, None],
            (1.0 - self.steps / self.max_steps)[:, None], self.phase[:, None] == self.phase_ids,
        ), dim=1)

    def step(self, action):
        action = action.clamp(-1, 1)
        # 输入已经是世界轴上的相对位移和旋转向量，直接用于阻尼最小二乘。
        error = action[:, :6] * self.action_scale * self.ik_weight
        jacobian = self.robot.get_jacobians()[:, self.palm - 1, :, self.arm]
        jacobian = jacobian * self.ik_weight[:, None]
        current = self.robot.get_dof_positions()[:, self.arm]
        if self.use_bounded_ik:
            # V20 在求解时同时考虑目标领先量、每步增量及机械限位。
            lo, hi = self.limits[:, self.arm, :].unbind(dim=-1)
            self.arm_goal.copy_(bounded_ik(
                jacobian, error, self.ik_damping, current, self.arm_goal, lo, hi,
            ))
            angles = self.arm_goal
        else:
            # 旧任务和历史模型回放继续使用原先的阻尼解与逐关节裁剪。
            transpose = jacobian.transpose(1, 2)
            solution = torch.linalg.solve_ex(jacobian @ transpose + self.ik_damping, error.unsqueeze(-1)).result
            delta = (transpose @ solution).squeeze(-1)
            delta *= .12 / delta.abs().amax(dim=1, keepdim=True).clamp(min=.12)
            angles = current + delta
            if self.lift_only:
                # 零增量保持上一步的目标。限制目标领先实际关节的幅度，避免遇到阻挡时积累大误差。
                lo, hi = self.limits[:, self.arm, :].unbind(dim=-1)
                self.arm_goal.copy_((self.arm_goal + delta).clamp(current - .12, current + .12).clamp(lo, hi))
                angles = self.arm_goal
        self.targets[:, self.arm] = self._compensate(angles, self.ids.long())
        self.targets[:, self.fingers] = self._finger_targets(action)
        self._set_targets(self.ids)
        self._advance()
        return self._finish_step(action)

    def _finger_targets(self, action):
        """旧任务使用单一手形插值，统一环境可覆盖此接口独立控制各指。"""
        grip = self._grip_command(action)
        if self.top_grasp:
            fingers = torch.lerp(self.neutral, self.open, (grip + 1).clamp(max=1))
            return torch.lerp(fingers, self.closed, grip.clamp(min=0))
        return torch.lerp(self.open, self.closed, (grip + 1) / 2)

    def _placement_status(self, state, offset, action):
        """同时检查完整入盒、松手和静止时间。只在需要放置的课程中调用。"""
        z = offset[:, 2]
        # 旋转三个单位基向量，取绝对值后沿基向量求和，得到方块的世界轴包围半宽。
        extent = rotate(state["cube_quat"][:, None], self.axes)
        extent = extent.abs().sum(dim=1) * CUBE_HALF_SIZE
        speed = state["velocity"][:, :3].norm(dim=1)
        spin = state["velocity"][:, 3:].norm(dim=1)
        released = self._released(action) & (state["force"] <= .05).all(dim=1)
        settled = (
            self.lifted & released & ((offset[:, :2].abs() + extent[:, :2]) < self.bin_half_xy).all(dim=1)
            & ((z - extent[:, 2] - BIN_FLOOR_Z).abs() < .008)
            & (z + extent[:, 2] <= BIN_RIM_Z + .002) & (speed < .01) & (spin < .10)
        )
        self.settled_steps = torch.where(settled, self.settled_steps + 1, 0)
        success = self.settled_steps * self.dt >= .25
        return success, speed

    def _finish_step(self, action):
        state = self._state()
        # 连续三个策略步（0.1 秒）满足当前方案的夹持条件。
        contact = self._pinch_contact(state)
        self.contact_steps = torch.where(contact, self.contact_steps + 1, 0)
        grasped = self.contact_steps >= 3
        height = state["cube"][:, 2] - self.rest_height
        previously_lifted = self.lifted.clone()
        self.lifted |= grasped & (height >= .10)
        self.grasped = grasped
        self.steps += 1
        if self.align_only:
            return self._finish_align(state, action)
        if self.lift_only and not self.full_task:
            return self._finish_lift(state, action, contact, height)
        offset = state["cube"] - self.bin_position
        success, speed = self._placement_status(state, offset, action)
        failure = ((state["cube"][:, 2] < TABLE_TOP_Z - .04)
                   | (self.lifted & ~grasped & (height < .008) & (speed < .08))) & ~success
        terminated = success | failure
        truncated = (self.steps >= self.max_steps) & ~terminated
        if self.full_task:
            terms = self._full_task_rewards(state, height, offset, previously_lifted, action)
        else:
            terms = self._rewards(state, action, height, offset)
        terms["placed"] = self.placement_reward * success
        terms["dropped"] = self.drop_penalty * failure
        self.last_action.copy_(action)
        observation = self._observation(state)
        if self.self_curriculum:
            self._remember_visit(0, terms["first_alignment"] > 0, state, observation)
            self._remember_visit(1, terms["first_lift"] > 0, state, observation)
        info = {"phase": self.phase, "grasped": grasped, "lifted": self.lifted, "success": success,
                "rewards": terms}
        return observation, sum(terms.values()), terminated, truncated, info

    def _remember_visit(self, stage, eligible, state, observation):
        rows = eligible.nonzero(as_tuple=True)[0]
        if not rows.numel():
            return
        self.visits[stage, rows] = True
        self.visited_joints[stage, rows] = state["q"][rows]
        self.visited_targets[stage, rows] = self.targets[rows]
        self.visited_cube[stage, rows] = self.cube.get_transforms()[self.cube_rows[rows]]
        reset_obs = observation[rows].clone()
        reset_obs[:, 22:44] = 0  # 回合复位会清零机器人和方块速度。
        reset_obs[:, 61:67] = 0
        reset_obs[:, -6] = 0
        reset_obs[:, -5] = 1
        self.visited_obs[stage, rows] = reset_obs

    def _align_error(self, cube_from_palm, palm_quat):
        # 奖励用目标姿态衡量误差，但动作仍由策略独立输出。
        offset = cube_from_palm - self.pinch_world
        clearance = (.45 * offset[:, :2].norm(dim=1)).clamp(max=.07)
        position = torch.cat((offset[:, :2], (offset[:, 2] + clearance)[:, None]), dim=1)
        angle = 2 * (palm_quat * self.reference).sum(dim=1).abs().clamp(max=1).acos()
        return position.norm(dim=1) + .065 * angle

    def _finish_align(self, state, action):
        """从自然起点主动转向、张手并停稳对准。"""
        error = self._align_error(state["cube"] - state["palm"], state["palm_quat"])
        progress = self.previous_approach_error - error
        self.previous_approach_error.copy_(error)
        finger_error = (state["q"][:, self.fingers] - self.open).square().mean(dim=1).sqrt()
        cube_shift = (state["cube"] - self.initial_cube).norm(dim=1)
        ready = self._alignment_ready(state, finger_error, cube_shift)
        self.settled_steps = torch.where(ready, self.settled_steps + 1, 0)
        success = self.settled_steps >= 4
        failed = (cube_shift > .028) | (state["cube"][:, 2] < TABLE_TOP_Z - .04)
        terminated = success | failed
        truncated = (self.steps >= self.max_steps) & ~terminated
        terms = {
            "pose_progress": 32.0 * progress.clamp(-.035, .035),
            "near_open": .025 * torch.exp(-error / .10 - finger_error / .35),
            "aligned": 12.0 * success,
            "displaced_cube": -2.0 * failed,
            "step_cost": torch.full_like(error, -.012),
        }
        self.last_action.copy_(action)
        info = {"phase": self.phase, "grasped": self.grasped, "lifted": self.lifted, "success": success,
                "rewards": terms}
        return self._observation(state), sum(terms.values()), terminated, truncated, info

    def _alignment_ready(self, state, finger_error, cube_shift):
        distance = self._distance(state)
        angle = 2 * (state["palm_quat"] * self.reference).sum(dim=1).abs().clamp(max=1).acos()
        return ((distance < .018) & (angle < .20) & (finger_error < .10) & (cube_shift < .012)
                & (state["dq"][:, self.arm].norm(dim=1) < .40)
                & (state["velocity"][:, :3].norm(dim=1) < .025))

    def _full_task_rewards(self, state, height, offset, previously_lifted, action):
        """在同一回合里为实测进展计分。阶段变化不会写入机器人状态或动作。"""
        finger_error = (state["q"][:, self.fingers] - self.open).square().mean(dim=1).sqrt()
        cube_shift = (state["cube"] - self.initial_cube).norm(dim=1)
        ready = self._alignment_ready(state, finger_error, cube_shift)
        approaching = ~self.aligned_once & ~self.earned_pinch
        first_align = approaching & ready
        self.aligned_once |= ready
        error = self._align_error(state["cube"] - state["palm"], state["palm_quat"])
        approach_progress = (self.previous_approach_error - error).clamp(-.035, .035)
        self.previous_approach_error.copy_(error)

        new_pinch = self.grasped & ~self.earned_pinch
        self.earned_pinch |= self.grasped
        previous_height = self.best_lift.clone()
        self.best_lift.copy_(torch.maximum(previous_height, self.grasped * height.clamp(0, .10)))
        transport_distance = (state["cube"] - self.release_target).norm(dim=1)
        transport_progress = (self.previous_transport_distance - transport_distance).clamp(-.035, .035)
        self.previous_transport_distance.copy_(transport_distance)
        above_bin = self.lifted & (offset[:, :2].norm(dim=1) < .055) & (offset[:, 2] > BIN_FLOOR_Z)
        self.phase = torch.where(above_bin, 3, torch.where(
            self.lifted, 2, (self.aligned_once | self.earned_pinch).long(),
        ))
        terms = {
            "approach_progress": 32.0 * approach_progress * approaching,
            "prepare_open": .025 * torch.exp(-error / .10 - finger_error / .35) * approaching,
            "first_alignment": 2.0 * first_align,
            "first_pinch": 2.0 * new_pinch,
            "lift_progress": 45.0 * (self.best_lift - previous_height),
            "first_lift": 8.0 * (self.lifted & ~previously_lifted),
            "transport_progress": 28.0 * transport_progress * self.lifted * self.grasped,
            "step_cost": torch.full_like(height, -.012),
        }
        if self.self_curriculum:
            travel = self.closed - self.open
            closure = (((state["q"][:, self.fingers] - self.open) * travel).sum(dim=1)
                       / travel.square().sum()).clamp(0, 1)
            # 姿态已对准后才给轻量的实测闭合反馈，稳定接触仍由物理判定。
            terms["close"] = .035 * closure * torch.exp(-error / .04) * self.aligned_once * ~self.earned_pinch
        return terms

    def _finish_lift(self, state, action, contact, height):
        """只为夹持和实际抬升计分，保留相向接触的判据。"""
        new_pinch = self.grasped & ~self.earned_pinch
        self.earned_pinch |= self.grasped
        previous = self.best_lift.clone()
        self.best_lift.copy_(torch.maximum(previous, height.clamp(0, .10) * self.grasped))
        # 夹稳并抬高 10 cm 后连续保持 0.1 秒才算成功。
        self.settled_steps = torch.where(self.grasped & (height >= .10), self.settled_steps + 1, 0)
        success = self.settled_steps >= 3
        failed = (state["cube"][:, 2] < TABLE_TOP_Z - .04) | (
            self.earned_pinch & ~self.grasped & (previous >= .04) & (height < .018)
        )
        terminated = success | failed
        truncated = (self.steps >= self.max_steps) & ~terminated
        # 精简实验只用三个原有项。保持终止和成功判据与原实验一致。
        terms = {
            "first_pinch": 1.5 * new_pinch,
            "lift_progress": 45.0 * (self.best_lift - previous),
            "lift_success": 12.0 * success,
        }
        if not self.simple_lift_reward:
            distance = self._distance(state)
            angle = 2 * (state["palm_quat"] * self.reference).sum(dim=1).abs().clamp(max=1).acos()
            ready = torch.exp(-((distance / .032).square() + (angle / .45).square()))
            # 用实际手指角计算闭合程度，保留旧版奖励作对照。
            travel = self.closed - self.open
            closure = (((state["q"][:, self.fingers] - self.open) * travel).sum(dim=1)
                       / travel.square().sum()).clamp(0, 1)
            slide = state["velocity"][:, :2].norm(dim=1).clamp(max=.35)
            terms.update({
                "close": .7 * self.dt * ready * closure * ~self.earned_pinch,
                "opposing_contact": .3 * self.dt * contact,
                "dropped": -3.0 * failed,
                "pushing": -4.0 * self.dt * slide * ~self.grasped * (height < .015),
                "step_cost": torch.full_like(height, -.01),
                "action_rate": -.01 * (action - self.last_action).square().sum(dim=1),
            })
        self.phase = torch.where(self.lifted, 2, 1)
        if self.approach_lift:
            reaching = ~self.aligned_once
            error = self._approach_error(state["cube"] - state["palm"], state["palm_quat"])
            aligned = (distance < .028) & (angle < .32)
            terms["approach_progress"] = 30.0 * (self.previous_approach_error - error).clamp(-.02, .02) * reaching
            terms["alignment"] = 2.0 * (reaching & aligned)
            # 用动作的小额奖励帮助张手接近，达到夹持窗口后由原抬升奖励接手。
            terms["prepare_open"] = .3 * self.dt * reaching * (1 - action[:, 6].abs())
            self.previous_approach_error.copy_(error)
            self.aligned_once |= aligned | self.grasped
            self.phase = torch.where(self.aligned_once, self.phase, 0)
        self.last_action.copy_(action)
        info = {"phase": self.phase, "grasped": self.grasped, "lifted": self.lifted, "success": success, "rewards": terms}
        return self._observation(state), sum(terms.values()), terminated, truncated, info

    def _approach_error(self, cube_from_palm, palm_quat):
        """ 横向距离较大时引导手掌留在方块上方，靠近后再下降到抓取高度。"""
        offset = cube_from_palm - self.pinch_world
        horizontal = offset[:, :2].norm(dim=1)
        clearance = (.55 * horizontal).clamp(max=.075)
        position = torch.cat((offset[:, :2], (offset[:, 2] + clearance)[:, None]), dim=1)
        angle = 2 * (palm_quat * self.reference).sum(dim=1).abs().clamp(max=1).acos()
        return position.norm(dim=1) + .045 * angle

    def _rewards(self, state, action, height, offset):
        distance = self._distance(state)
        progress = self.previous_distance - distance
        self.previous_distance = distance
        angle = 2 * (state["palm_quat"] * self.reference).sum(dim=1).abs().clamp(max=1).acos()
        aligned = (distance < .02) & (angle < torch.pi / 12)
        xy = offset[:, :2].norm(dim=1)
        # 只看水平距离，竖直提起和放低由各自的高度项负责。
        bin_progress = self.previous_bin_distance - xy
        self.previous_bin_distance = xy
        z = offset[:, 2]
        over_bin = (xy < .05) & (z >= BIN_FLOOR_Z) & (z <= .16)
        place = self.lifted & over_bin & (self.grasped | (self.phase == 3))
        transport = self.lifted & self.grasped & (z >= BIN_RIM_Z + CUBE_HALF_SIZE) & ~place
        grasp = (aligned | self.grasped) & ~(place | transport)
        reach = ~(grasp | transport | place)
        self.phase = grasp.long() + 2 * transport.long() + 3 * place.long()

        def proximity(error, scale):
            return 1 - torch.tanh(error / scale)

        openness = 1 - action[:, 6].abs() if self.top_grasp else (1 - action[:, 6]) / 2
        carry_error = (state["cube"] - self.carry_target).norm(dim=1)
        release_z = BIN_RIM_Z + CUBE_HALF_SIZE + .008
        # 张手只在接近方块且尚未对准时有用。对准后平滑切换为闭合引导。
        near = proximity(distance, .10)
        precision = proximity(distance, .03)
        orientation = proximity(angle, .5)
        ready = torch.exp(-((distance / .018).square() + (angle / .30).square()))
        # 将实际的 16 个关节角投影到张开到闭合的连线上，防止单靠发出闭合指令得分。
        finger_range = self.closed - self.open
        closure = ((state["q"][:, self.fingers] - self.open) * finger_range).sum(dim=1)
        closure = (closure / finger_range.square().sum()).clamp(0, 1)
        acquiring = reach | grasp
        # 两根手指各自给接触反馈。持续夹持和真实抬升的分值高于空手闭合。
        touch = (state["force"] / .5).clamp(0, 1).mean(dim=1)
        if self.top_grasp:
            # 俯抓只对相向接触给分。没有夹住时，方块在桌面的水平滑动要扣分。
            touch = touch * self._pinch_contact(state)
        rates = {
            "reach_coarse": acquiring * 1.5 * proximity(distance, .35),
            "reach_fine": acquiring * 2 * precision,
            "orientation": acquiring * near * orientation,
            "open": reach * .25 * near * (1 - ready) * openness,
            "close": acquiring * ready * closure,
            "touch": acquiring * near * touch,
            "grip": (grasp & self.grasped) * 2.5,
            "lift": (grasp & self.grasped) * 4 * (height / .10).clamp(0, 1),
            # 将原来固定的搬运分部分转到目标距离上，降低悬停在远处的收益。
            "transport_base": transport * 8.0,
            "hold": transport * 1.0,
            "goal_coarse": transport * 7 * proximity(carry_error, .40),
            "goal_fine": transport * 3 * proximity(carry_error, .05),
            "place_base": place * 20.0,
            "center": place * 2 * proximity(xy, .05),
            "lower": place * 2 * proximity((z - release_z).clamp(min=0), .04),
            "release": (place & (z <= .135)) * 3 * openness,
            "settle": place * 2 * (self.settled_steps * self.dt / .25).clamp(max=1),
            "action_rate": -.01 * (action - self.last_action).square().sum(dim=1),
            "joint_velocity": -.001 * state["dq"].square().sum(dim=1),
        }
        terms = {name: rate * (self.dt * DENSE_SCALE) for name, rate in rates.items()}
        # 进展按米计，靠近 1 cm 得 0.04 分，退回同样距离扣回。这里不再乘时间步长。
        terms["approach_progress"] = acquiring * 4.0 * progress
        # 稳定夹住后立即引导方向，包含抬升期间和跨入盒口的那一步。
        # 每向盒心靠近 1 cm 得 0.12 分，远离 1 cm 扣 0.12 分，松手后自由落体不给分。
        transport_progress = self.grasped & self.lifted if self.top_grasp else self.grasped
        terms["transport_progress"] = transport_progress * 12.0 * bin_progress
        if self.top_grasp:
            sliding = state["velocity"][:, :2].norm(dim=1).clamp(max=.35)
            pushed = ~self.grasped & (height < .015) & (state["force"] > .05).any(dim=1)
            terms["pushing"] = -4.0 * self.dt * sliding * pushed
        return terms


def rotate(quat, vector):
    """将 xyzw 四元数应用到向量，允许广播前面的环境维和基向量维。"""
    xyz, vector = torch.broadcast_tensors(quat[..., :3], vector)
    twice_cross = 2 * torch.linalg.cross(xyz, vector)
    return vector + quat[..., 3:] * twice_cross + torch.linalg.cross(xyz, twice_cross)
