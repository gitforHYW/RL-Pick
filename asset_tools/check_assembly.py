"""Drive the PiPER wrist and an Allegro finger in an Isaac Sim test scene."""

# argparse 是 Python 标准库，用来声明和解析终端参数。
import argparse
# pathlib 的 Path 用对象表示文件路径。
from pathlib import Path

# SimulationApp 是 Isaac Sim 的启动入口。
from isaacsim import SimulationApp


# __file__ 是当前脚本路径。resolve().parents[1] 找到 RLpick，再用 / 拼接装配 USD 路径。
ASSET_PATH = Path(__file__).resolve().parents[1] / "assets/robots/piper_allegro.usda"
# 列表推导式按 PiPER 模型的命名生成 joint1 到 joint6。range(1, 7) 不包含右端点 7。
ARM_JOINTS = [f"joint{index}" for index in range(1, 7)]
# 两层 for 依次遍历四根手指和每根手指的 0～3 号关节。
# f-string 将变量填入模型的命名模板，例如 index_joint_1。
FINGER_JOINTS = [f"{finger}_joint_{index}" for finger in ("index", "middle", "ring", "thumb") for index in range(4)]


# 调用者传入 Isaac Sim 应用 app，以及终端参数解析出的无界面标志 headless。
def check(app, headless):
    # NumPy 用于创建关节目标数组。as np 为 NumPy 起一个常用短别名。
    import numpy as np
    # omni.usd 来自 Isaac Sim 的 Omniverse 扩展，用于访问当前 USD 场景。
    import omni.usd
    # World 是 Isaac Sim 管理场景、物理时间步和重置的接口。
    from isaacsim.core.api import World
    # SingleArticulation 控制一整棵关节树，SingleRigidPrim 用于读取单个刚体的状态。
    from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
    # ArticulationAction 是 Isaac Sim 定义的动作数据对象，可携带关节目标。
    from isaacsim.core.utils.types import ArticulationAction
    # set_camera_view() 修改显示窗口的视角，方便观察腕部和手指。
    from isaacsim.core.utils.viewports import set_camera_view
    # pxr 是 USD 接口。在已经启动应用之后导入矩阵工具、物理类型和依赖检查工具。
    from pxr import Gf, UsdPhysics, UsdUtils

    # API 返回依赖图层、其他资产依赖、未解析路径三项。这里用 _ 丢弃前两项。
    _, _, missing = UsdUtils.ComputeAllDependencies(str(ASSET_PATH))
    # missing 非空意味着带有无法加载的引用，先报告这些路径再停止检查。
    if missing:
        raise FileNotFoundError(f"Unresolved assembly assets: {missing}")

    # dt 是时间步长，单位秒。这里物理解算每步 1/120 秒，渲染间隔 1/60 秒。
    # stage_units_in_meters=1.0 表示 1 个场景长度单位等于 1 米。
    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120, rendering_dt=1.0 / 60)
    # 在 World 的场景管理器里添加 Isaac Sim 自带的地面。
    world.scene.add_default_ground_plane()
    # get_context() 取得当前 Omniverse USD 上下文，get_stage() 返回窗口使用的场景。
    stage = omni.usd.get_context().get_stage()
    # 此处是 Stage 树里的节点路径，和磁盘上的 ASSET_PATH 属于两种路径。
    robot_path = "/World/PiPERAllegro"
    # 定义 Xform 节点，再把本地装配 USD 引用到它下面。
    stage.DefinePrim(robot_path, "Xform").GetReferences().AddReference(str(ASSET_PATH))
    # 列表推导式遍历 Stage，只收集应用了 ArticulationRootAPI 的节点路径。
    # 该接口标记一棵物理关节树的根。
    roots = [prim.GetPath() for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    # len() 取列表长度，!= 判断是否有缺失或多余的关节树根。
    if len(roots) != 1:
        # raise 中断测试，把实际找到的根路径写进错误信息。
        raise RuntimeError(f"Expected a single articulation root, found {roots}")

    # 用模型路径创建机器人控制对象，把它注册给 World 以便在 reset 时初始化。
    # reset_xform_properties=False 保留 USD 已写好的变换属性和顺序。
    robot = world.scene.add(SingleArticulation(robot_path, name="piper_allegro", reset_xform_properties=False))
    # not 将布尔值取反。只有开窗模式才需要设置观察视角。
    if not headless:
        # eye 是相机所在的世界 XYZ，target 是相机看向的世界 XYZ，单位是米。
        set_camera_view(eye=[1.05, -0.75, 0.75], target=[0.20, 0.0, 0.25])
    # 重置场景并初始化物理句柄，之后才能读取关节和刚体状态。
    world.reset()
    # link6 和 palm_link 分别来自 PiPER 腕部、Allegro 手掌。
    # 这两个对象在 reset 后单独创建，用来读取连杆位姿。
    wrist = SingleRigidPrim(f"{robot_path}/Arm/link6", name="wrist", reset_xform_properties=False)
    palm = SingleRigidPrim(f"{robot_path}/Arm/Allegro/palm_link", name="palm", reset_xform_properties=False)
    # initialize() 将腕部读取对象绑定到已启动的物理仿真。
    wrist.initialize()
    # 同样绑定手掌读取对象。
    palm.initialize()
    # 对列表使用 + 是拼接。再转成集合，从而按名字核对关节，接受模型内部的不同顺序。
    expected = set(ARM_JOINTS + FINGER_JOINTS)
    # num_dof 是 PhysX 识别出的自由度数量，dof_names 是实际关节名列表。
    # or 表示任一检查失败都报错，同时检查数量能避免集合掩盖重复命名。
    if robot.num_dof != len(expected) or set(robot.dof_names) != expected:
        raise RuntimeError(f"Expected 6 arm and 16 finger joints, found {robot.dof_names}")
    # Python 索引从 0 开始。前面确认只有一项，因此 roots[0] 就是唯一的关节树根。
    print(f"Articulation root: {roots[0]}")
    # flush=True 立即输出，可在仿真继续运行时实时查看。
    print(f"Verified {robot.num_dof} actuated joints: 6 arm + 16 hand", flush=True)

    # 这是 check() 内定义的辅助函数。它可以读取外层的 robot、world 和 headless。
    # targets 由调用者传入，元素按 PhysX 的关节索引排列，转动关节目标以弧度计。
    def move(targets):
        # 构造关节位置动作，再交给 articulation 控制器。动力学由仿真逐步求解。
        robot.apply_action(ArticulationAction(joint_positions=targets))
        # range(180) 迭代 180 次。_ 表示这里不使用循环计数。
        for _ in range(180):
            # 推进一步仿真。开窗时同时渲染，无界面时省去这个步骤中的渲染。
            world.step(render=not headless)

    # body 参数是腕部或手掌的 SingleRigidPrim。返回该刚体相对世界的齐次变换矩阵。
    def body_transform(body):
        # get_world_pose() 返回位置和四元数。逗号分隔的两个变量分别接收这两项。
        position, orientation = body.get_world_pose()
        # orientation 的顺序是 (w, x, y, z)。map(float, ...) 将数组元素变成 Python 浮点数，
        # * 把返回序列拆成四个构造参数。SetRotate() 把该四元数写入 4×4 矩阵的旋转部分。
        transform = Gf.Matrix4d(1).SetRotate(Gf.Quatd(*map(float, orientation)))
        # Vec3d 用三个位置分量构造三维向量。SetTranslateOnly() 写平移并保留刚才设置的旋转。
        return transform.SetTranslateOnly(Gf.Vec3d(*map(float, position)))

    # before 和 after 是同一变换在两个时刻的值，用来比较相对旋转角。
    def rotation_difference(before, after):
        # Gf 矩阵采用行向量约定。after * inverse(before) 得到在旧坐标系中表达的相对变换。
        # ExtractRotation().GetAngle() 返回旋转角（度），abs() 仅取角度大小。
        return abs((after * before.GetInverse()).ExtractRotation().GetAngle())

    # 初始化所有关节目标为零，长度等于物理引擎报告的自由度数量。
    targets = np.zeros(robot.num_dof)
    # zip() 将臂关节名和初始角度一一配对。for 左侧的两个变量接收这一对。
    for joint, angle in zip(ARM_JOINTS, (0.0, 0.9, -1.2, 0.0, 0.5, 0.0)):
        # 通过 get_dof_index() 查真实关节索引，再将弧度制初始角写入对应数组位置。
        targets[robot.get_dof_index(joint)] = angle
    # thumb_joint_0 是拇指根部关节，给它一个 0.28 rad 的初始目标。
    targets[robot.get_dof_index("thumb_joint_0")] = 0.28
    # set_joint_positions() 直接设置仿真状态，用于快速放到测试起始姿态。
    robot.set_joint_positions(targets)
    # move() 让驱动器持续保持这个目标，等待机械臂在物理求解中稳定。
    move(targets)

    # before 记录转腕前的实际关节角。之后的变化量都根据实际读数来算。
    before = robot.get_joint_positions()
    # 分别记录转腕前腕部、手掌到世界的变换。
    wrist_before, palm_before = body_transform(wrist), body_transform(palm)
    # 按 Gf 的行向量约定，先手掌到世界，再世界到腕部，得到手掌在腕部中的位姿。
    palm_in_wrist = palm_before * wrist_before.GetInverse()
    # joint6 来自 PiPER 模型。使用关节名查索引，方便只修改该关节的目标。
    wrist_index = robot.get_dof_index("joint6")
    # index_joint_1 来自 Allegro 模型，是本次用于弯曲测试的食指关节。
    finger_index = robot.get_dof_index("index_joint_1")
    # 宣布第一段测试，方便结合窗口动作定位当前步骤。
    print("Test 1: rotating the wrist while holding finger targets", flush=True)
    # += 在原腕部目标上增加 0.35 rad；targets 中的其他元素保留各自的目标值。
    targets[wrist_index] += 0.35
    # 下发目标并等待腕部运动完成。
    move(targets)
    # after_wrist 和 palm_after 分别保存转腕后的实际关节角和手掌世界位姿。
    after_wrist = robot.get_joint_positions()
    palm_after = body_transform(palm)
    # 将转腕后的手掌位姿表达在转腕后的腕部坐标系中，检查安装相对位姿是否变化。
    relative_after = palm_after * body_transform(wrist).GetInverse()
    # 下标从两次数组取同一个腕关节，后值减前值得到实际转腕量，单位弧度。
    wrist_delta = after_wrist[wrist_index] - before[wrist_index]
    # 手掌在世界坐标系中的旋转变化，单位度。
    palm_rotation = rotation_difference(palm_before, palm_after)
    # ExtractTranslation() 取两个手掌相对腕部的位置。GetLength() 计算其差向量的长度。
    mount_drift = (relative_after.ExtractTranslation() - palm_in_wrist.ExtractTranslation()).GetLength()
    # 旋转漂移也是在腕部坐标系比较。固定连接正常时，该值应接近零。
    mount_rotation = rotation_difference(palm_in_wrist, relative_after)
    # 相邻的两个 f-string 在函数参数括号内拼接。:.3f 和 :.1f 控制小数位数，
    # mount_drift 乘 1000 把米转成毫米，便于查看很小的连接误差。
    print(f"Wrist moved {wrist_delta:.3f} rad; palm rotated {palm_rotation:.1f} deg; "
          f"mount drift {mount_drift * 1000:.3f} mm / {mount_rotation:.3f} deg", flush=True)
    # 同时要求腕部和手掌确实转动，以及安装处位移误差 ≤ 2 mm、角度误差 ≤ 2°。
    if wrist_delta < 0.20 or palm_rotation < 10.0 or mount_drift > 0.002 or mount_rotation > 2:
        # 任一条件不满足，就停止测试并报告固定连接的检查失败。
        raise RuntimeError("Wrist and palm did not move together as expected")

    # 第二段测试检验单独控制食指时，腕部是否还能保持目标姿态。
    print("Test 2: flexing the index finger while holding the arm targets", flush=True)
    # 仅将食指关节的目标增加 0.45 rad。
    targets[finger_index] += 0.45
    # 下发食指和原臂关节的目标，通过物理仿真驱动机器人。
    move(targets)
    # 记录第二段动作完成后的实际关节角。
    after_finger = robot.get_joint_positions()
    # 用两次实际的食指角相减，得到独立弯曲量。
    finger_delta = after_finger[finger_index] - after_wrist[finger_index]
    # 用两次实际的腕角相减并取绝对值，得到腕部漂移量。
    wrist_drift = abs(after_finger[wrist_index] - after_wrist[wrist_index])
    # 用弧度报告食指运动和腕部漂移，格式为三位小数。
    print(f"Index finger moved {finger_delta:.3f} rad; wrist drift {wrist_drift:.3f} rad", flush=True)
    # 食指至少弯曲 0.25 rad，腕部漂移至多 0.08 rad；有一项不符合就判失败。
    if finger_delta < 0.25 or wrist_drift > 0.08:
        raise RuntimeError("The index finger did not flex independently of the arm")

    # 到达这里说明关节树、腕手联动和食指独立运动三项检查均通过。
    print("Assembly check passed.", flush=True)
    # 无界面模式通过后直接结束函数；开窗模式给观察者保留最后的姿态。
    if not headless:
        print("Close Isaac Sim or press Ctrl+C to exit the viewer.", flush=True)
        # pause() 暂停仿真时间线，最后的姿态仍能在窗口里看到。
        world.pause()
        # while 循环只要窗口还开着就持续运行，保持视角操作和界面响应。
        while app.is_running():
            # update() 处理一帧应用事件。因为时间线已暂停，机器人保持测试后的姿态。
            app.update()


# 通过终端直接运行时，Python 将 __name__ 设为 "__main__"，然后执行下面的入口。
if __name__ == "__main__":
    # __doc__ 是文件开头的模块说明。用它作为 --help 中显示的命令描述。
    parser = argparse.ArgumentParser(description=__doc__)
    # store_true 表示传入 --headless 时为 True，省略这个开关时为 False。
    parser.add_argument("--headless", action="store_true", help="Verify the assembly without a window.")
    # parse_args() 读取命令行。连字符命名的选项在 args 对象里可作为属性读取。
    args = parser.parse_args()
    # 把终端开关传给 Isaac Sim 启动器，决定是否创建窗口。
    simulation_app = SimulationApp({"headless": args.headless})
    # 传入应用对象和界面模式，执行装配验证。
    check(simulation_app, args.headless)
    # 检查结束后关闭应用并释放资源。
    simulation_app.close()
