"""PiPER–Allegro 单环境抓放任务，供自写 PPO 采样。"""

import json
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation

# SimulationApp 启动后才能导入 Isaac Sim 传感器和下面的场景模块。
from isaacsim.core.api.sensors import RigidContactView
from pxr import Sdf

from rlpick.sim.robot_control import RobotControl
from rlpick.sim.scene import ARM_HOME, BIN_POSITION, CUBE_SCALE, CUBE_START, TABLE_TOP_Z, build_scene


PLAN_PATH = Path(__file__).resolve().parents[3] / "configs/pick_place_waypoints.json"
# 盒子的局部尺寸来自 open_bin.usda。方块源尺寸是 6 cm，乘以场景中的 0.8 缩放。
BIN_INNER_HALF_XY = np.array([0.1045, 0.132])
BIN_FLOOR_Z = 0.026
BIN_RIM_Z = 0.078
CUBE_HALF_SIZE = 0.030 * CUBE_SCALE
# 根据已验证的拇指、食指夹持姿态，测得夹持中心相对手掌原点的偏移。不是世界坐标。
PINCH_IN_PALM = np.array([0.068, -0.088, 0.046])


# 规划轨迹在 grasp 路点张手停稳时测得的世界姿态，四元数顺序为 wxyz。
GRASP_ROTATION = Rotation.from_quat([-0.510951, -0.770662, -0.127462, 0.358836], scalar_first=True)
PHASES = ("reach", "grasp", "transport", "place")
# 每秒最多 29 分。默认 30 Hz、折扣 0.99 时，缩放后无限保持的折扣回报上限为 43.5，
# 低于立即成功的 50 分，避免策略为了持续拿放置阶段分数而拒绝松手。
DENSE_SCALE = 0.45
CARRY_TARGET = np.asarray(BIN_POSITION) + np.array([0.0, 0.0, 0.13])


def proximity(distance: float, scale: float) -> float:
    """距离为零时得 1 分，距离越大越接近 0。scale 与 distance 的单位相同。"""
    return float(1.0 - np.tanh(distance / scale))


def cube_is_settled_in_bin(position, orientation, velocity, spin) -> bool:
    """根据整个方块的包围范围和速度，判断它是否静止在盒底。"""

    # abs(R) × 半边长得到旋转后的方块沿世界 XYZ 三轴的投影半宽，因而会检查整块是否装得下。
    rotation = Rotation.from_quat(orientation, scalar_first=True).as_matrix()
    extent = np.abs(rotation) @ np.full(3, CUBE_HALF_SIZE)
    # 当前盒子轴与世界坐标轴平行。用盒底原点把世界位置换成盒内局部坐标。
    offset = position - np.asarray(BIN_POSITION)
    inside_xy = np.all(np.abs(offset[:2]) + extent[:2] < BIN_INNER_HALF_XY)
    on_floor = abs(offset[2] - extent[2] - BIN_FLOOR_Z) < 0.008
    below_rim = offset[2] + extent[2] <= BIN_RIM_Z + 0.002
    quiet = np.linalg.norm(velocity) < 0.01 and np.linalg.norm(spin) < 0.10
    return bool(inside_xy and on_floor and below_rim and quiet)


class PickPlaceEnv:
    """兼容 reset/step 返回约定的单环境，物理与状态都由 Isaac Sim 提供。"""

    action_dim = 7
    observation_dim = 79 + len(PHASES)

    def __init__(self, *, max_steps: int = 450, physics_steps: int = 4, render: bool = False):
        # 默认每秒决策 30 次，最多 15 秒。每次策略动作占据 4 个 1/120 秒的物理步。
        if max_steps < 1 or physics_steps < 1:
            raise ValueError("max_steps and physics_steps must be positive.")
        self.max_steps = max_steps
        self.physics_steps = physics_steps
        self.render = render
        self.scene = build_scene()
        self.control = RobotControl(self.scene.robot)
        self._physics_dt = self.scene.world.get_physics_dt()

        # 共享已经用物理抓放验证过的张开与捏合姿态。策略的最后一维连续插值两者，
        # 首版集中练习接近、定位和松手，仍然通过 16 个实际手指关节与方块接触。
        plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        self._open_fingers = np.asarray(plan["finger_targets_rad"]["opened"])
        self._closed_fingers = np.asarray(plan["finger_targets_rad"]["closed"])
        self.control.set_finger_gains(**plan["finger_drive"])

        # 两个过滤视图只读各自手指连杆与 DexCube 接触的力。碰到桌面或另一根手指不算夹住方块。
        arm_path = Sdf.Path(self.scene.robot.prim_path).GetParentPath()
        self._contact_views = [
            RigidContactView(
                prim_paths_expr=f"{arm_path}/Allegro/{finger}_link_.*",
                filter_paths_expr=[self.scene.cube.prim_path],
                name=f"{finger}_cube_contact",
                prepare_contact_sensors=True,
                disable_stablization=False,  # Isaac Sim 5.1 API 中这个参数采用此拼写。
                max_contact_count=64,
            )
            for finger in ("index", "thumb")
        ]
        for view in self._contact_views:
            view.initialize()

        # 记录不含物体随机化的初始状态。先标记为已结束，让第一次 step 前必须调用 reset。
        self._home = self.scene.robot.get_joints_default_state().positions.copy()
        self._home[self.control.finger_indices] = self._open_fingers
        self._done = True

    def reset(self) -> tuple[np.ndarray, dict]:
        """恢复初始位置和速度，等待方块落稳，返回观察和附加信息。"""

        # 在运行中的同一物理场景直接写入重置状态，现有的刚体和接触查询句柄可以继续使用。
        self.scene.robot.set_joint_positions(self._home)
        self.scene.robot.set_joint_velocities(np.zeros_like(self._home))
        self.scene.cube.set_world_pose(position=np.asarray(CUBE_START), orientation=np.array([1.0, 0.0, 0.0, 0.0]))
        self.scene.cube.set_linear_velocity(np.zeros(3))
        self.scene.cube.set_angular_velocity(np.zeros(3))
        self.control.set_finger_targets(self._open_fingers)
        # 重置过程中让方块自然落桌，并刷新机械臂的重力补偿。这里的物理步不计入回合长度。
        for _ in range(25):
            self.control.set_arm_targets(ARM_HOME)
            self._advance(4)

        self._steps = 0
        self._settled_time = 0.0
        self._has_lifted = False
        self._phase = "reach"
        self._done = False
        self._last_action = np.zeros(self.action_dim)
        self._last_action[6] = -1.0  # 第七维是开合，-1 对应张手。
        state = self._read_state()
        self._rest_height = state["cube_pos"][2]
        return self._observation(state), {"step": 0, "success": False, "phase": self._phase}

    def step(self, action: ArrayLike) -> tuple[np.ndarray, float, bool, bool, dict]:
        """执行归一化动作并返回 observation, reward, terminated, truncated, info。"""

        self._require_reset()
        action = np.asarray(action, dtype=float)
        if action.shape != (self.action_dim,) or not np.isfinite(action).all():
            raise ValueError("action must contain seven finite values.")
        action = np.clip(action, -1.0, 1.0)
        before = self._read_state()
        # 前三维最多分别改变世界 XYZ 1.2 cm，随后三维为以世界轴表示的旋转向量。
        # SciPy 复合增量旋转和当前姿态，输出 Isaac Sim 使用的 wxyz 四元数。
        target = before["palm_pos"] + 0.012 * action[:3]
        current_rotation = Rotation.from_quat(before["palm_quat"], scalar_first=True)
        target_rotation = Rotation.from_rotvec(0.08 * action[3:6]) * current_rotation
        self.control.move_palm(target, target_rotation.as_quat(scalar_first=True))
        self._set_grip(action[6])
        self._advance(self.physics_steps)
        return self._finish_step(before, action, self.physics_steps)

    def step_joint_targets(self, arm: ArrayLike, grip: float, *, physics_steps: int):
        """用规划好的关节路点测试同一套奖励和结束判定。PPO 使用上面的 step()。"""

        self._require_reset()
        if physics_steps < 1 or not np.isfinite(grip) or not -1 <= grip <= 1:
            raise ValueError("physics_steps must be positive and grip must be between -1 and 1.")
        before = self._read_state()
        self._set_grip(grip)
        # 路点回归检查沿用已验证的规划脚本每 6 步刷新一次重力补偿的节奏。
        for start in range(0, physics_steps, 6):
            self.control.set_arm_targets(arm)
            self._advance(min(6, physics_steps - start))
        action = np.zeros(self.action_dim)
        action[6] = grip
        return self._finish_step(before, action, physics_steps)

    def _require_reset(self) -> None:
        # 终止和超时都需要显式 reset。这样最后一个观测不会在 step 内被下一回合的初始观测覆盖。
        if self._done:
            raise RuntimeError("Call reset() before starting a new episode.")

    def _set_grip(self, command: float) -> None:
        # 将 [-1, 1] 映射到 [0, 1]，再在两组 16 关节目标之间连续插值。
        fraction = (float(command) + 1.0) / 2.0
        self.control.set_finger_targets(self._open_fingers + fraction * (self._closed_fingers - self._open_fingers))

    def _advance(self, steps: int) -> None:
        for index in range(steps):
            # 保证带界面与无界面使用同一个物理步长。render() 只在界面模式刷新画面。
            self.scene.world.step(render=False)
            if self.render and index % 4 == 0:
                self.scene.world.render()

    def _read_state(self) -> dict:
        palm_pos, palm_quat = self.control.get_palm_pose()
        cube_pos, cube_quat = self.scene.cube.get_world_pose()
        # 传入 dt 把 PhysX 存储的冲量除以步长得到牛顿。每根手指取接触力最大的连杆。
        force = np.array([
            np.linalg.norm(view.get_contact_force_matrix(dt=self._physics_dt), axis=-1).max()
            for view in self._contact_views
        ])
        pinch_offset = Rotation.from_quat(palm_quat, scalar_first=True).apply(PINCH_IN_PALM)
        return {
            "palm_pos": palm_pos,
            "palm_quat": palm_quat,
            "cube_pos": cube_pos,
            "cube_quat": cube_quat,
            "cube_velocity": self.scene.cube.get_linear_velocity(),
            "cube_spin": self.scene.cube.get_angular_velocity(),
            "pinch_error": cube_pos - (palm_pos + pinch_offset),
            "force": force,
            "grasped": bool(np.all(force > 0.05)),
        }

    def _observation(self, state: dict) -> np.ndarray:
        # q 和 dq 按 PhysX 的固定顺序各取 22 个数。再拼接手掌与方块位姿、方块相对盒子的位置、
        # 方块速度、夹持接触力、上一动作和三个进度变量。float32 便于直接送入 PyTorch。
        observation = np.concatenate((
            self.scene.robot.get_joint_positions(), self.scene.robot.get_joint_velocities(),
            state["palm_pos"], state["palm_quat"],
            state["cube_pos"] - state["palm_pos"], state["cube_quat"],
            state["cube_pos"] - BIN_POSITION, state["cube_velocity"], state["cube_spin"],
            state["force"], self._last_action,
            [float(self._has_lifted), min(1.0, self._settled_time / 0.25), 1.0 - self._steps / self.max_steps],
            # 独热编码让网络看见当前阶段，例如搬运阶段为 [0, 0, 1, 0]。
            [float(self._phase == name) for name in PHASES],
        ))
        return observation.astype(np.float32)

    def _finish_step(self, before: dict, action: np.ndarray, physics_steps: int):
        # 先读执行动作后的物理状态，再计算奖励和结束信号。脚本和 PPO 使用同一个判定过程。
        state = self._read_state()
        dt = self._physics_dt * physics_steps
        self._steps += 1
        grasped = state["grasped"]
        height = state["cube_pos"][2] - self._rest_height
        # 连续两次读到双指接触且方块被抬高 10 cm，才记录抬升成功。
        self._has_lifted |= bool(before["grasped"] and grasped and height >= 0.10)

        # 张开手指、失去双指接触且方块在盒底静止，连续满 0.25 秒才判成功。
        released = action[6] <= -0.5 and bool(np.all(state["force"] <= 0.05))
        settled = self._has_lifted and released and cube_is_settled_in_bin(
            state["cube_pos"], state["cube_quat"], state["cube_velocity"], state["cube_spin"]
        )
        self._settled_time = self._settled_time + dt if settled else 0.0
        success = self._settled_time + 1e-9 >= 0.25
        # 方块掉到桌面以下立即失败；若已抬起，松脱后重新停在桌面高度也判失败。
        fell = state["cube_pos"][2] < TABLE_TOP_Z - 0.04
        dropped = self._has_lifted and not grasped and height < 0.008 and np.linalg.norm(state["cube_velocity"]) < 0.08
        failure = bool(fell or dropped) and not success
        terminated = bool(success or failure)
        truncated = self._steps >= self.max_steps and not terminated
        self._done = terminated or truncated

        # 先算动作差，再记录当前动作。否则两次相减会永远是零。
        terms = self._phase_rewards(state, action, height, dt)
        self._last_action = action.copy()
        # 事件奖励只在终止那一步结算，不乘 dt。成功和失败互斥。
        terms["placed"] = 50.0 * success
        terms["dropped"] = -10.0 * failure
        # info 中保留细分奖励和关键状态，后续可直接记到训练日志。
        info = {
            "step": self._steps,
            "phase": self._phase,
            "success": bool(success),
            "failure": failure,
            "grasped": grasped,
            "lifted": self._has_lifted,
            "settled_time": self._settled_time,
            "cube_position": state["cube_pos"].copy(),
            "rewards": terms,
        }
        return self._observation(state), float(sum(terms.values())), terminated, truncated, info

    def _phase_rewards(self, state: dict, action: np.ndarray, height: float, dt: float) -> dict:
        """每步重新检查阶段条件，失去夹持或偏离盒口时允许退回。"""
        distance = np.linalg.norm(state["pinch_error"])
        # 两个旋转相乘得到相对旋转，magnitude() 返回最短转角，单位为弧度。
        palm = Rotation.from_quat(state["palm_quat"], scalar_first=True)
        angle = (GRASP_ROTATION.inv() * palm).magnitude()
        aligned = distance < 0.02 and angle < np.deg2rad(15)
        grasped = state["grasped"]
        offset = state["cube_pos"] - BIN_POSITION
        xy_error = np.linalg.norm(offset[:2])
        # 盒心周围 5 cm 为释放区域，给方块旋转和下落漂移留出余量。
        # 进入放置后允许松手，方块离开区域则失去放置奖励。
        over_bin = xy_error < 0.05 and BIN_FLOOR_Z <= offset[2] <= 0.16
        if self._has_lifted and over_bin and (grasped or self._phase == "place"):
            self._phase = "place"
        elif self._has_lifted and grasped and offset[2] >= BIN_RIM_Z + CUBE_HALF_SIZE:
            self._phase = "transport"
        elif aligned or grasped:
            self._phase = "grasp"
        else:
            self._phase = "reach"

        # 第七维 -1 表示张手，+1 表示闭合。映射后 1 表示完全张开。
        openness = (1.0 - float(action[6])) / 2.0
        if self._phase == "reach":
            rates = {
                "reach_coarse": proximity(distance, 0.20),
                "reach_fine": 2.0 * proximity(distance, 0.03),
                "orientation": proximity(angle, 0.5),
                "open": 0.5 * openness,
            }
        elif self._phase == "grasp":
            # 方块相对手的误差衡量对准程度，单独抬高手掌拿不到抬升分。
            rates = {
                "grasp_base": 5.0,
                "alignment": proximity(distance, 0.03),
                "grip": 2.0 * grasped,
                "lift": 3.0 * grasped * np.clip(height / 0.10, 0.0, 1.0),
            }
        elif self._phase == "transport":
            # 目标是盒口上方的三维点，先跨过盒沿再下降。
            goal_distance = np.linalg.norm(state["cube_pos"] - CARRY_TARGET)
            rates = {
                "transport_base": 12.0,
                "hold": 1.0 * grasped,
                "goal_coarse": 3.0 * proximity(goal_distance, 0.30),
                "goal_fine": 3.0 * proximity(goal_distance, 0.05),
            }
        else:
            # 释放时让方块底面略高于盒沿。落入盒内时保留下降得分。
            release_z = BIN_RIM_Z + CUBE_HALF_SIZE + 0.008
            can_release = offset[2] <= 0.135
            rates = {
                "place_base": 20.0,
                "center": 2.0 * proximity(xy_error, 0.05),
                "lower": 2.0 * proximity(max(0.0, offset[2] - release_z), 0.04),
                "release": 3.0 * openness * can_release,
                "settle": 2.0 * min(self._settled_time / 0.25, 1.0),
            }

        # 每秒的奖励和惩罚统一乘以实际仿真秒数。dot(x, x) 即各分量平方之和。
        change = action - self._last_action
        velocity = self.scene.robot.get_joint_velocities()
        rates["action_rate"] = -0.01 * np.dot(change, change)
        rates["joint_velocity"] = -0.001 * np.dot(velocity, velocity)
        return {name: float(rate * dt * DENSE_SCALE) for name, rate in rates.items()}
