"""Build the PiPER–Allegro USD from the local source assets."""

# math 和 pathlib 都是 Python 标准库。radians 把角度转为弧度。
from math import radians
# Path 用对象表示文件路径，支持用 / 拼接路径片段。
from pathlib import Path

# SimulationApp 是 Isaac Sim 的启动入口，负责加载 Kit 和 USD 扩展。
from isaacsim import SimulationApp


# __file__ 是当前脚本的路径。resolve() 转成绝对路径，parents[1] 从
# asset_tools/build_assembly.py 回到 RLpick。大写 ROBOT_DIR 表示模块级常量。
ROBOT_DIR = Path(__file__).resolve().parents[1] / "assets" / "robots"


# def 定义函数。build() 读取两份模型并把装配关系写入新的 USD 文件。
def build():
    # 放在函数内是为了等 SimulationApp 启动后再导入。
    # pxr 是 USD 的 Python 接口。Gf 提供矩阵和四元数，PhysxSchema 提供
    # PhysX 专用属性，Usd 管理场景与 Prim，UsdGeom 管理变换与几何，
    # UsdPhysics 定义关节和驱动，UsdUtils 提供资产路径处理工具。
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdUtils

    # output_path 指向独立的装配文件。USDA 是可以用编辑器打开的文本格式。
    output_path = ROBOT_DIR / "piper_allegro.usda"
    # Stage 是 USD 场景及其图层的组合视图。先在内存里建场景，最后才导出到磁盘。
    stage = Usd.Stage.CreateInMemory()
    # 让一个场景长度单位对应一米，以便用米数填写安装偏移。
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # Tokens.z 是 USD 定义的 Z 轴标记，表示场景向上方向。
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    # Prim 是 Stage 树中的节点。Xform 定义可设置位姿的节点，GetPrim() 取出其通用 Prim 对象。
    root = UsdGeom.Xform.Define(stage, "/PiPERAllegro").GetPrim()
    # 设置默认 Prim，外部场景引用该文件时可直接加载整套装配体。
    stage.SetDefaultPrim(root)
    # GetPath() 返回 USD 场景树路径。AppendChild() 追加单个节点名，与磁盘文件路径无关。
    arm_path = root.GetPath().AppendChild("Arm")
    # 手作为 Arm 的子节点，路径是 /PiPERAllegro/Arm/Allegro。
    hand_path = arm_path.AppendChild("Allegro")
    # 在装配层先定义机械臂节点，作为引用原资产的入口。
    arm = stage.DefinePrim(arm_path, "Xform")
    # str() 把 pathlib 的 Path 转为文本。AddReference() 把源 USD 的默认 Prim 组合进 Arm 节点。
    arm.GetReferences().AddReference(str(ROBOT_DIR / "piper/piper.usd"))

    # for 逐个处理元组中的路径。名字来自原 PiPER USD，其中 gripper_base、
    # link7 和 link8 属于原夹爪；后面三个节点是驱动或连接这些连杆的关节。
    for name in ("gripper_base", "link7", "link8", "joints/joint6_to_gripper_base", "joints/joint7", "joints/joint8"):
        # AppendPath() 可追加带斜杠的多级路径。SetActive(False) 在装配层停用 Prim，
        # 它和它的子节点将退出此 Stage 的有效场景，原始 PiPER 文件继续保留这些节点。
        stage.GetPrimAtPath(arm_path.AppendPath(name)).SetActive(False)

    # 在 Arm 下定义 Allegro 的引用入口，再加载本地的右手模型。
    hand = stage.DefinePrim(hand_path, "Xform")
    # 引用入口 USD 后，USD 还会根据其中的相对引用加载几何和其他图层。
    hand.GetReferences().AddReference(str(ROBOT_DIR / "allegro/allegro_hand_instanceable.usd"))
    # ArticulationRootAPI 标记一棵独立的物理关节树。取消手模型的根标记，让 PiPER 作为总根。
    hand.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    # Allegro 源文件的 root_joint 将手固定到世界。在当前装配层将它停用。
    stage.GetPrimAtPath(hand_path.AppendChild("root_joint")).SetActive(False)

    # link6 是 PiPER 第六关节之后的腕部刚体，也是原夹爪的安装侧。
    wrist = stage.GetPrimAtPath(arm_path.AppendChild("link6"))
    # allegro_mount 是手模型自带的安装座。安装座到手掌的固定连接继续使用源模型的定义。
    mount = stage.GetPrimAtPath(hand_path.AppendChild("allegro_mount"))
    # XformCache 在同一次计算中复用各节点的位姿，默认读取 USD 的默认时间。
    cache = UsdGeom.XformCache()
    # Matrix4d(1.0) 是 4×4 单位矩阵。SetTranslate() 写入纯平移。这里约定
    # 安装座的轴与腕部局部轴对齐，沿腕部局部 +Z 偏移 0.003 米。
    wrist_to_mount = Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0, 0, 0.003))
    # GetLocalToWorldTransform() 把局部坐标变到世界坐标。Gf 采用行向量约定，
    # 从左到右应用变换。安装座到世界，再乘世界到手，得到安装座在手中的位姿。
    mount_in_hand = cache.GetLocalToWorldTransform(mount) * cache.GetLocalToWorldTransform(hand).GetInverse()
    # 圆括号允许把计算分成多行。这里依次经过手 → 安装座 → 腕部 → 世界 → Arm，
    # 得到 Allegro 相对于它的父节点 Arm 的局部变换。
    hand_in_arm = (
        mount_in_hand.GetInverse()
        * wrist_to_mount
        * cache.GetLocalToWorldTransform(wrist)
        * cache.GetLocalToWorldTransform(arm).GetInverse()
    )
    # Xformable 封装有变换能力的 Prim。MakeMatrixXform() 让局部位姿使用单个矩阵，
    # Set() 写入刚算出的位姿，使视觉位置与后面定义的固定关节一致。
    UsdGeom.Xformable(hand).MakeMatrixXform().Set(hand_in_arm)

    # FixedJoint 是 USD 物理固定关节，用来锁住两个刚体的相对位置和朝向。
    joint = UsdPhysics.FixedJoint.Define(stage, arm_path.AppendPath("joints/wrist_to_allegro"))
    # Body0 是关节第一端。SetTargets() 接收路径列表，这里只有腕部一个目标。
    joint.CreateBody0Rel().SetTargets([wrist.GetPath()])
    # Body1 是关节第二端，指向手模型的安装座刚体。
    joint.CreateBody1Rel().SetTargets([mount.GetPath()])
    # LocalPos0 是连接点在 Body0 局部坐标中的位置。ExtractTranslation() 取出平移部分。
    joint.CreateLocalPos0Attr(Gf.Vec3f(wrist_to_mount.ExtractTranslation()))
    # LocalRot0 是连接坐标系相对腕部的旋转。Quatf(1) 是不旋转的单位四元数。
    joint.CreateLocalRot0Attr(Gf.Quatf(1))
    # LocalPos1 使用 Vec3f(0) 表示 (0, 0, 0)，把另一端连接点放在安装座原点。
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    # LocalRot1 为单位四元数，采用安装座自身的轴向。
    joint.CreateLocalRot1Attr(Gf.Quatf(1))
    # 仅禁用这对固定连接刚体之间的碰撞，减少接合面重合引发的约束冲突。
    joint.CreateCollisionEnabledAttr(False)

    # 读取 PiPER 原有的根关节。它把机械臂底座固定在世界坐标系。
    art_root = stage.GetPrimAtPath(arm_path.AppendChild("root_joint"))
    # Apply() 给根关节应用 PhysX 的关节树配置接口，返回可写专用属性的对象。
    articulation = PhysxSchema.PhysxArticulationAPI.Apply(art_root)
    # 允许关节树内部的连杆参与自碰撞。前面固定连接对的碰撞过滤仍生效。
    articulation.CreateEnabledSelfCollisionsAttr(True)
    # 求解器的位置迭代次数，用于求解接触和关节位置约束。
    articulation.CreateSolverPositionIterationCountAttr(16)
    # 求解器的速度迭代次数，用于求解速度相关的约束。
    articulation.CreateSolverVelocityIterationCountAttr(4)

    # PrimRange() 从 arm 开始遍历有效的子树，范围也包括刚添加的手。
    for prim in Usd.PrimRange(arm):
        # IsA() 判断节点的 USD 类型。只为转动关节写角度驱动。
        if prim.IsA(UsdPhysics.RevoluteJoint):
            # HasPrefix() 按 USD 路径判断这个关节是否位于 Allegro 子树下。
            is_finger = prim.GetPath().HasPrefix(hand_path)
            # 条件表达式按关节类别选参数。逗号左侧是元组解包，
            # stiffness 是位置误差增益，damping 是速度误差增益。数值按弧度制设定。
            stiffness, damping = (3.0, 0.15) if is_finger else (350.0, 30.0)
            # DriveAPI 是 USD 的关节驱动接口，"angular" 表示旋转轴上的驱动。
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            # "force" 使用力或力矩形式的驱动。这里的关节是转动关节，对应力矩。
            drive.CreateTypeAttr("force")
            # 原参数按每弧度计。USD 的角度目标用度，乘 π/180 将增益换成每度。
            drive.CreateStiffnessAttr(stiffness * radians(1))
            # 阻尼同样要从每 rad/s 换算到每 deg/s。
            drive.CreateDampingAttr(damping * radians(1))
            # 只给手指设置新的限值，机械臂从 PiPER 源文件继承驱动上限。
            if is_finger:
                # MaxForce 在角度驱动中表示最大力矩。这里的手指限值是 0.5 N·m。
                drive.CreateMaxForceAttr(0.5)

    # 字典把构建时使用的绝对路径映射为相对输出 USD 所在目录的路径。
    relative_paths = {
        str(ROBOT_DIR / "piper/piper.usd"): "./piper/piper.usd",
        str(ROBOT_DIR / "allegro/allegro_hand_instanceable.usd"): "./allegro/allegro_hand_instanceable.usd",
    }
    # GetRootLayer() 取出装配文件要写入的最外层 USD。lambda 是临时函数，
    # 对每个路径执行 dict.get(键, 默认值)。字典中存在该路径就替换，否则返回原路径。
    UsdUtils.ModifyAssetPaths(stage.GetRootLayer(), lambda path: relative_paths.get(path, path))
    # Export() 把当前装配层写到文件。if not 检查导出是否返回失败。
    if not stage.GetRootLayer().Export(str(output_path)):
        # raise 主动报告错误。f-string 会把大括号中的表达式插入文本。
        raise OSError(f"Unable to export {output_path}")
    # flush=True 让成功信息立即输出到终端。
    print(f"Saved {output_path}", flush=True)


# Python 直接运行此文件时，__name__ 是 "__main__"。导入时只加载定义。
if __name__ == "__main__":
    # headless=True 表示启动 Isaac Sim 的运行环境并省去桌面窗口。
    app = SimulationApp({"headless": True})
    # 执行装配构建并写出文件。
    build()
    # 构建成功后关闭本次启动的 Isaac Sim。
    app.close()
