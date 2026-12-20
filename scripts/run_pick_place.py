"""用已标定的关节路点和物理接触执行一次抓放。"""

import argparse
import json
import sys
from pathlib import Path

from isaacsim import SimulationApp


# 根据脚本位置找到项目根目录。两份 JSON 分别存放俯抓与原有侧抓的关节角。
PROJECT_DIR = Path(__file__).resolve().parents[1]
PLAN_PATHS = {
    "top": PROJECT_DIR / "configs/pick_place_top_grasp_waypoints.json",
    "side": PROJECT_DIR / "configs/pick_place_waypoints.json",
}


def run(app: SimulationApp, headless: bool, plan_path: Path, check_top_grasp: bool) -> None:
    # 这些接口在 Isaac Sim 启动后导入。NumPy 用来插值路径和检查速度。
    import numpy as np
    from isaacsim.core.utils.viewports import set_camera_view
    from scipy.spatial.transform import Rotation

    from rlpick.envs.pick_place_env import cube_is_settled_in_bin
    from rlpick.sim.robot_control import ARM_JOINTS, FINGER_JOINTS, RobotControl
    from rlpick.sim.scene import ARM_HOME, BIN_POSITION, build_scene

    # read_text() 读取文件文本，json.loads() 转成字典。臂关节顺序为 joint1～joint6，
    # 手指按食指、中指、无名指、拇指排列，每根手指按关节 0～3 排列，角度均为弧度。
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    waypoints = {name: np.asarray(angles) for name, angles in plan["arm_waypoints_rad"].items()}
    opened = np.asarray(plan["finger_targets_rad"]["opened"])
    closed = np.asarray(plan["finger_targets_rad"]["closed"])

    # 俯抓从正前方的 home 出发，手指轻微弯曲。抓取预形使用单独的 opened 目标。
    start_waypoint = plan.get("start_waypoint")
    home = np.asarray(ARM_HOME) if start_waypoint is None else waypoints[start_waypoint]
    neutral = np.asarray(plan["finger_targets_rad"].get("neutral", opened))
    initial_positions = None
    if start_waypoint is not None:
        initial_positions = dict(zip(ARM_JOINTS + FINGER_JOINTS, np.concatenate((home, neutral)), strict=True))

    # build_scene() 初始化物理。RobotControl 使用这个已运行的关节树读取状态并发送位置目标。
    scene = build_scene(initial_joint_positions=initial_positions)
    robot = RobotControl(scene.robot)
    # ** 将字典键值展开为具名参数 stiffness 和 damping。参数只作用于此次仿真中的手指驱动。
    robot.set_finger_gains(**plan["finger_drive"])
    if not headless:
        set_camera_view(eye=[1.0, -0.82, 0.66], target=[0.30, 0.0, 0.18])

    def advance(arm_angles, finger_angles, steps):
        # 手指收到目标后由位置驱动持续追踪。臂的目标每 6 个物理步刷新一次重力补偿。
        robot.set_finger_targets(finger_angles)
        for index in range(steps):
            if index % 6 == 0:
                robot.set_arm_targets(arm_angles)
            # render=False 每次只走一个物理步，方便两种模式使用同一条时间轨迹。
            scene.world.step(render=False)
            if not headless and (index + 1) % 4 == 0:
                # 单独刷新画面，不额外推进物理。关闭窗口时终止当前动作。
                scene.world.render()
                if not app.is_running():
                    raise KeyboardInterrupt

    def move_arm(start, end, fingers, samples):
        # linspace 生成从 0 到 1 的等间隔比例。跳过 0 因为已经位于上一段起点。
        # 在关节空间做线性插值，每个采样目标保持四个物理步。
        for fraction in np.linspace(0, 1, samples + 1)[1:]:
            advance((1 - fraction) * start + fraction * end, fingers, 4)

    def move_fingers(arm, start, end, samples):
        # 固定臂目标，逐步闭合或张开手。方块只通过手指碰撞、摩擦及其自身重力运动。
        for fraction in np.linspace(0, 1, samples + 1)[1:]:
            advance(arm, (1 - fraction) * start + fraction * end, 5)

    def cube_center():
        # get_world_pose() 返回位置和四元数。这里提取位置，并复制一份用于记录轨迹前后的差。
        return scene.cube.get_world_pose()[0].copy()

    def check_hand_back(label):
        # Allegro 的手背法向是手掌坐标系的 -Z。用实际四元数把它转到世界坐标系。
        # 单位向量与世界 +Z 的点积等于它们夹角的余弦，因此取旋转结果的 Z 分量。
        _, palm_quaternion = robot.get_palm_pose()
        back = Rotation.from_quat(palm_quaternion, scalar_first=True).apply([0, 0, -1])
        angle = np.degrees(np.arccos(np.clip(back[2], -1.0, 1.0)))
        print(f"{label}时，实测手背偏离竖直向上 {angle:.1f}°", flush=True)
        if check_top_grasp and angle > 30.0:
            raise RuntimeError(f"{label}时，手背偏离竖直向上超过 30°。")

    def check_placed():
        # 复用强化学习环境的几何与速度判定，使演示验收使用同一组盒子尺寸和静止阈值。
        position, quaternion = scene.cube.get_world_pose()
        velocity = scene.cube.get_linear_velocity()
        spin = scene.cube.get_angular_velocity()
        print(f"方块最终中心（m） {position.round(4)}，速度 {np.linalg.norm(velocity):.4f} m/s", flush=True)
        if not cube_is_settled_in_bin(position, quaternion, velocity, spin):
            raise RuntimeError("松手后，方块未完全落入盒内并静止。")

    print("1/5 从初始姿态接近方块", flush=True)
    advance(home, neutral, 75)
    if check_top_grasp:
        check_hand_back("起始")
    start_position = cube_center()
    approach_start = home
    if check_top_grasp:
        # 先保持自然手形转向方块，再在桌面上方完成张手准备。
        approach_start = waypoints["carry_start"]
        move_arm(home, approach_start, neutral, 36)
        move_fingers(approach_start, neutral, opened, 14)
    move_arm(approach_start, waypoints["pregrasp"], opened, 32)
    move_arm(waypoints["pregrasp"], waypoints["approach_mid"], opened, 15)
    move_arm(waypoints["approach_mid"], waypoints["approach_low"], opened, 12)
    move_arm(waypoints["approach_low"], waypoints["grasp"], opened, 10)
    advance(waypoints["grasp"], opened, 24)

    print("2/5 拇指与食指合拢，抬起方块", flush=True)
    move_fingers(waypoints["grasp"], opened, closed, 21)
    advance(waypoints["grasp"], closed, 50)
    check_hand_back("夹持")
    move_arm(waypoints["grasp"], waypoints["lift_low"], closed, 20)
    move_arm(waypoints["lift_low"], waypoints["lift"], closed, 16)
    # 用实际方块高度验收抬升。手抬起来但方块没跟着走时，脚本在这里报错。
    raised = cube_center()[2] - start_position[2]
    print(f"实测抬升 {raised * 100:.1f} cm", flush=True)
    if raised < 0.05:
        raise RuntimeError("灵巧手未把方块抬离桌面至少 5 cm。")

    print("3/5 保持夹持，搬运到盒口上方", flush=True)
    move_arm(waypoints["lift"], waypoints["carry_start"], closed, 12)
    move_arm(waypoints["carry_start"], waypoints["carry_mid_1"], closed, 21)
    move_arm(waypoints["carry_mid_1"], waypoints["carry_mid_2"], closed, 21)
    move_arm(waypoints["carry_mid_2"], waypoints["release"], closed, 21)
    advance(waypoints["release"], closed, 30)
    # 只有方块还在盒口上方才继续松手。为方块的大小和松手后的轻微漂移留出余量。
    over_bin = cube_center() - np.asarray(BIN_POSITION)
    if over_bin[2] < 0.10 or np.any(np.abs(over_bin[:2]) > (0.07, 0.09)):
        raise RuntimeError("搬运结束时方块未处于盒口上方。")

    print("4/5 在盒口松手，等待落稳", flush=True)
    move_fingers(waypoints["release"], closed, opened, 15)
    advance(waypoints["release"], opened, 150)
    print("5/5 沿盒口上方的路点撤离", flush=True)
    move_arm(waypoints["release"], waypoints["carry_mid_2"], opened, 21)
    move_arm(waypoints["carry_mid_2"], waypoints["carry_mid_1"], opened, 21)
    advance(waypoints["carry_mid_1"], opened, 60)
    check_placed()
    print("抓放成功。", flush=True)

    if not headless:
        # 暂停物理但继续刷新界面，方便最后查看方块和盒子。
        scene.world.pause()
        while app.is_running():
            app.update()


def main() -> None:
    # 直接在终端运行时，Python 默认只加入 scripts/。补入项目的 src/ 以找到 rlpick 包。
    sys.path.insert(0, str(PROJECT_DIR / "src"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="只运行仿真验证，不显示窗口。")
    parser.add_argument("--plan", choices=PLAN_PATHS, default="top", help="top 为俯抓，side 为原侧抓。")
    args = parser.parse_args()
    # 在导入仿真接口前先启动 Isaac Sim。
    app = SimulationApp({"headless": args.headless})
    try:
        run(app, args.headless, PLAN_PATHS[args.plan], check_top_grasp=args.plan == "top")
    except KeyboardInterrupt:
        # Ctrl+C 或主动关窗口时进入这里，随后正常关闭应用。
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()
