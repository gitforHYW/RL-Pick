"""PiPER–Allegro 的单环境手掌位姿与手指位置控制。"""

# Mapping 表示按键查值的对象。这里允许用「关节名 → 目标角」的字典单独控制某些手指。
from collections.abc import Mapping

import numpy as np
# ArrayLike 用于类型注解，表示列表、元组或 NumPy 数组等可转换为数组的输入。
from numpy.typing import ArrayLike
# Rotation 仅用于四元数和旋转向量的转换，逆运动学在下面用 NumPy 实现。
from scipy.spatial.transform import Rotation

# 在 SimulationApp 启动后导入本模块。Articulation 提供批量 Jacobian 接口，
# SingleArticulation 是 build_scene() 已初始化的控制对象，SingleRigidPrim 用来读手掌位姿。
from isaacsim.core.prims import Articulation, SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction
# Sdf.Path 用于处理 USD 场景树路径，例如取父节点或拼接子节点路径。
from pxr import Sdf


# 名字来自 PiPER 和 Allegro 的装配 USD，顺序也是对外控制接口约定的输入顺序。
ARM_JOINTS = tuple(f"joint{index}" for index in range(1, 7))
FINGER_JOINTS = tuple(f"{finger}_joint_{index}" for finger in ("index", "middle", "ring", "thumb") for index in range(4))


class RobotControl:
    """读取已初始化的单台机器人，并向它发关节位置目标。"""

    def __init__(self, robot: SingleArticulation) -> None:
        # robot 来自 build_scene().robot。保存它以沿用已经初始化的关节控制器。
        self.robot = robot
        # 用关节名查询 PhysX 实际采用的列索引，由此支持内部关节顺序与接口顺序不同的情况。
        self.arm_indices = np.array([robot.get_dof_index(name) for name in ARM_JOINTS], dtype=np.int32)
        self.finger_indices = np.array([robot.get_dof_index(name) for name in FINGER_JOINTS], dtype=np.int32)

        # SingleArticulation 的公开接口可以发动作。额外建立同一台机器人的状态视图，
        # 用 Articulation 的公开接口读 Jacobian 和关节限位。该操作既不复制模型，也不会新建关节树。
        self._view = Articulation(prim_paths_expr=robot.prim_path, reset_xform_properties=False)
        self._view.initialize()
        # get_dof_limits() 返回形状为 (机器人数量, 关节数量, 2) 的数组，最后两项是下限和上限。
        self._joint_limits = np.asarray(self._view.get_dof_limits()[0])
        # get_gains() 返回位置刚度 Kp 和速度阻尼 Kd。这里需要臂关节的 Kp（单位 N·m/rad）。
        stiffness, _ = self._view.get_gains(joint_indices=self.arm_indices)
        self._arm_stiffness = np.asarray(stiffness[0])
        if np.any(self._arm_stiffness <= 0):
            raise ValueError("Arm position drives must have positive stiffness.")

        # Isaac Sim 会把 robot.prim_path 解析为真正的关节树根 Arm/root_joint。
        # 从这个节点回到父节点 Arm，再拼接装配 USD 中的手掌路径。手掌原点是 IK 的控制点。
        arm_path = Sdf.Path(robot.prim_path).GetParentPath()
        palm_path = arm_path.AppendPath("Allegro/palm_link")
        self._palm = SingleRigidPrim(str(palm_path), name="control_palm", reset_xform_properties=False)
        self._palm.initialize()
        # 固定基座的 Jacobian 省略第一条刚体（基座），因此刚体索引需要减 1。
        # 检查形状可以防止误把这个索引规则用到浮动基座机器人上。
        jacobians = self._view.get_jacobians()
        if jacobians.shape[1:] != (self._view.num_bodies - 1, 6, robot.num_dof):
            raise ValueError("RobotControl requires the fixed-base PiPER–Allegro articulation.")
        self._palm_row = self._view.get_body_index("palm_link") - 1

    def get_palm_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """读取手掌在世界坐标系中的位置（米）和四元数（w, x, y, z）。"""

        # get_world_pose() 由 Isaac Sim 提供，两个返回值可以直接传给 move_palm()。
        return self._palm.get_world_pose()

    def move_palm(self, position: ArrayLike, orientation: ArrayLike | None = None) -> tuple[float, float | None]:
        """执行一次差分 IK 更新，返回发指令前的距离误差（米）和姿态误差（弧度）。

        position 是世界坐标系中的 XYZ。orientation 是可选的世界坐标系四元数，按
        (w, x, y, z) 排列。调用者在每次更新后推进仿真，再用相同目标调用本方法。
        """

        # asarray 将输入转为数组。要求 XYZ 各有一个有限实数，防止无效输入流入求解器。
        target_pos = np.asarray(position, dtype=float)
        if target_pos.shape != (3,) or not np.isfinite(target_pos).all():
            raise ValueError("position must contain three finite world XYZ coordinates.")

        current_pos, current_quat = self.get_palm_pose()
        # 用目标减当前实际位置。Jacobian 的前三行给出世界坐标 XYZ 的线速度。
        position_error = target_pos - current_pos
        distance = float(np.linalg.norm(position_error))
        # 第 0 项选择唯一的机器人，_palm_row 选手掌刚体；第二次索引只留下六个臂关节的列。
        # Jacobian 是关节速度到手掌速度的局部线性映射，后三行是世界坐标的角速度。
        jacobian = self._view.get_jacobians()[0, self._palm_row][:, self.arm_indices]
        angle_error = None
        if orientation is None:
            # 没有传入四元数时只控制位置，方程只使用 XYZ 三行。
            jacobian = jacobian[:3]
            error = position_error
        else:
            target_quat = np.asarray(orientation, dtype=float)
            if target_quat.shape != (4,) or not np.isfinite(target_quat).all() or np.linalg.norm(target_quat) < 1e-8:
                raise ValueError("orientation must be a finite nonzero quaternion in (w, x, y, z) order.")
            # SciPy 接收四元数后会归一化。scalar_first=True 对应 Isaac Sim 的 wxyz 顺序。
            target_rotation = Rotation.from_quat(target_quat, scalar_first=True)
            current_rotation = Rotation.from_quat(current_quat, scalar_first=True)
            # R_target × R_current 的逆得到世界轴上的相对旋转。as_rotvec() 的方向代表旋转轴，
            # 长度代表转动角度（弧度）。
            rotation_error = (target_rotation * current_rotation.inv()).as_rotvec()
            angle_error = float(np.linalg.norm(rotation_error))
            # 同时缩放姿态误差与 Jacobian 的角速度行。这里把 1 rad 的误差按 0.2 m 的权重处理。
            orientation_weight = 0.20
            jacobian[3:] *= orientation_weight
            error = np.concatenate((position_error, orientation_weight * rotation_error))

        # 阻尼最小二乘公式为 Δq = Jᵀ (JJᵀ + λ²I)⁻¹ e。
        # np.eye 创建单位矩阵；solve 直接解线性方程，避免显式求逆。
        damping = 0.03
        system = jacobian @ jacobian.T + damping**2 * np.eye(len(error))
        delta = jacobian.T @ np.linalg.solve(system, error)
        # 限制单次更新中最大关节变化为 0.12 rad。统一缩放六个分量，保留求解方向。
        delta *= 0.12 / max(0.12, np.max(np.abs(delta)))
        # get_joint_positions() 读取实际角度，在实际角度上累加 IK 增量。
        arm_angles = self.robot.get_joint_positions(joint_indices=self.arm_indices)
        self.set_arm_targets(arm_angles + delta)
        return distance, angle_error

    def set_arm_targets(self, angles: ArrayLike) -> None:
        """按 joint1～joint6 的顺序给机械臂设置关节目标（弧度）。"""

        # 直接关节控制与 IK 共用限位和重力补偿，方便脚本执行已经规划好的关节路径。
        targets = np.asarray(angles, dtype=float)
        if targets.shape != self.arm_indices.shape or not np.isfinite(targets).all():
            raise ValueError("Expected six finite arm joint angles in radians.")
        # PhysX 根据当前姿态和整套机器人质量计算抵消重力所需的关节力矩。
        # 位置驱动的静态力矩约为 Kp × 角度偏移。用重力力矩除以 Kp，得到该给目标角补多少弧度，
        # 避免手的重量让手掌停在目标下方。限制补偿幅度，再按模型限位裁剪最终指令。
        gravity_torque = self._view.get_generalized_gravity_forces(joint_indices=self.arm_indices)[0]
        gravity_offset = np.clip(gravity_torque / self._arm_stiffness, -0.10, 0.10)
        limits = self._joint_limits[self.arm_indices]
        targets = np.clip(targets + gravity_offset, limits[:, 0], limits[:, 1])
        # 只向臂关节的索引发目标，已下发的手指指令可以继续保持。
        self.robot.apply_action(ArticulationAction(joint_positions=targets, joint_indices=self.arm_indices))

    def set_finger_targets(self, angles: ArrayLike | Mapping[str, float]) -> None:
        """设置手指目标角（弧度）。可传 16 个角度，或只传需改变的关节名及目标角。"""

        if isinstance(angles, Mapping):
            # 字典可以只包含某几根手指的关节。用集合差集找出不属于手指的名字并报告。
            unknown = angles.keys() - set(FINGER_JOINTS)
            if unknown or not angles:
                raise ValueError(f"Provide at least one valid finger joint. Unknown names: {sorted(unknown)}")
            # 字典的键和值保持对应迭代顺序，所以下面的索引和目标一一配对。
            indices = np.array([self.robot.get_dof_index(name) for name in angles], dtype=np.int32)
            targets = np.asarray(list(angles.values()), dtype=float)
        else:
            # 数组接口按 FINGER_JOINTS 顺序接收 16 个角，方便后面的脚本或 PPO 直接传动作。
            indices = self.finger_indices
            targets = np.asarray(angles, dtype=float)
        if targets.shape != indices.shape or not np.isfinite(targets).all():
            raise ValueError(f"Expected {len(indices)} finite finger angles in radians.")
        # 手指也按装配模型的关节范围裁剪；目标仅写入本次指定的手指关节。
        limits = self._joint_limits[indices]
        targets = np.clip(targets, limits[:, 0], limits[:, 1])
        self.robot.apply_action(ArticulationAction(joint_positions=targets, joint_indices=indices))

    def set_finger_gains(self, stiffness: float, damping: float) -> None:
        """为手指设置本次仿真的位置驱动增益。"""

        # Kp 是每弧度误差产生的力矩，Kd 是随角速度增加的阻尼。
        # 检查输入并只修改手指增益，USD 中的关节限位和最大力矩仍管用。
        if not np.isfinite((stiffness, damping)).all() or stiffness <= 0 or damping < 0:
            raise ValueError("Finger gains must have positive stiffness and nonnegative damping.")
        # Isaac Sim 的公开 set_gains() 接收「机器人数量 × 关节数」的数组。
        shape = (1, len(self.finger_indices))
        self._view.set_gains(
            kps=np.full(shape, stiffness),
            kds=np.full(shape, damping),
            joint_indices=self.finger_indices,
        )
