"""在 Isaac Sim 中搭建 PiPER–Allegro 单环境抓放场景。"""

# dataclass 来自 Python 标准库。下面用它把仿真世界和两个物体句柄放在一起返回。
from dataclasses import dataclass
# Path 用来定位项目内的 USD 文件，支持用 / 拼接路径。
from pathlib import Path

# np 是 NumPy 的常用别名。Isaac Sim 的位置、颜色和关节角接口接收 NumPy 数组。
import numpy as np
# 这些接口需要在 SimulationApp 启动后才可导入，因此预览入口会在启动后导入本模块。
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction
# UsdGeom 写入场景节点的变换，UsdLux 定义灯光，UsdPhysics 用来确认方块的刚体节点。
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics


# __file__ 是 scene.py 的路径。parents[3] 依次跨过 sim、rlpick、src，定位到 RLpick。
ASSET_DIR = Path(__file__).resolve().parents[3] / "assets"
# 大写命名表示场景参数。所有长度用米，三个位置分量按世界坐标系 X、Y、Z 排列。
TABLE_TOP_Z = 0.0
FLOOR_Z = -0.74
CUBE_START = (0.36, -0.16, TABLE_TOP_Z + 0.055)
BIN_POSITION = (0.31, 0.17, TABLE_TOP_Z)
CUBE_SCALE = 0.8
# 这组六个弧度值沿用装配验证的起始姿态，顺序对应 PiPER 的 joint1 至 joint6。
ARM_HOME = (0.0, 0.9, -1.2, 0.0, 0.5, 0.0)


@dataclass
class PickPlaceScene:
    """保存预览脚本需要的仿真对象。"""

    # 类型注解标明句柄的来源。@dataclass 根据这三个字段自动生成构造函数。
    world: World
    robot: SingleArticulation
    cube: SingleRigidPrim


def build_scene(*, initial_joint_positions: dict[str, float] | None = None) -> PickPlaceScene:
    """创建场景并让装配体保持初始关节目标，方块由物理引擎接管。"""

    # physics_dt 是物理步长，rendering_dt 是渲染间隔。1.0 表示每个场景长度单位为一米。
    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120, rendering_dt=1.0 / 60)
    # get_context() 取得当前 Isaac Sim 的 USD 上下文，get_stage() 返回当前场景树。
    stage = omni.usd.get_context().get_stage()

    # 用 FixedCuboid 创建有碰撞的静态立方体，size=1.0 与 scale 配合使用，
    # 让 scale 三个值直接等于最终的长、宽、高。地面顶面位于 FLOOR_Z。
    FixedCuboid(
        prim_path="/World/Floor",
        name="floor",
        position=np.array([0.25, 0.0, FLOOR_Z - 0.025]),
        size=1.0,
        scale=np.array([5.0, 5.0, 0.05]),
        color=np.array([0.30, 0.34, 0.38]),
    )
    # DomeLight 为整个场景提供环境光。灯光由本场景生成，无需下载环境贴图。
    fill = UsdLux.DomeLight.Define(stage, "/World/FillLight")
    fill.CreateIntensityAttr(350.0)
    # DistantLight 模拟来自固定方向的平行光，补上桌面和模型的高光与阴影。
    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(1800.0)
    # AddRotateXYZOp() 创建角度制的旋转属性，Vec3f 表示绕 X、Y、Z 的旋转分量。
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(-35.0, -25.0, 0.0))

    robot_path, cube_path = author_pick_place(stage, "/World")
    robot = world.scene.add(SingleArticulation(robot_path, name="piper_allegro", reset_xform_properties=False))
    cube = world.scene.add(SingleRigidPrim(cube_path, name="dex_cube", reset_xform_properties=False))

    # 第一次 reset 让 Isaac Sim 解析关节和刚体。之后可以查询关节索引并设置姿态。
    world.reset()
    # 每个自由度占据数组中的一个位置。用关节名查索引，避免依赖物理引擎的排列顺序。
    home = np.zeros(robot.num_dof)
    for index, angle in enumerate(ARM_HOME, start=1):
        home[robot.get_dof_index(f"joint{index}")] = angle
    # 把拇指根部放在装配验证时用的 0.28 rad 位置，其他手指沿用上面数组里的零值。
    home[robot.get_dof_index("thumb_joint_0")] = 0.28
    # 演示可以按关节名指定起点。机械臂和手指从第一帧就处于指定姿态。
    if initial_joint_positions is not None:
        for name, angle in initial_joint_positions.items():
            home[robot.get_dof_index(name)] = angle
    # 保存机器人默认关节状态。同时把当前关节放到这个姿态，并给驱动器设同样的目标。
    robot.set_joints_default_state(positions=home)
    robot.set_joint_positions(home)
    robot.apply_action(ArticulationAction(joint_positions=home))

    # 返回句柄。预览脚本用 world 推进仿真，用 robot 和 cube 读取实际状态。
    return PickPlaceScene(world=world, robot=robot, cube=cube)


def author_pick_place(stage, root: str) -> tuple[str, str]:
    """在指定根节点下创建可复制的桌子、机器人、盒子和方块。"""
    # 先定义桌子的父节点，便于在 Stage 树里统一选中桌面和桌腿。
    UsdGeom.Xform.Define(stage, f"{root}/Table")
    # 桌板厚 0.06 m，中心放在桌面以下 0.03 m。由于桌面 Z=0，装配体可以保持源 USD 的底座位置。
    FixedCuboid(
        prim_path=f"{root}/Table/Top",
        name="table_top",
        position=np.array([0.25, 0.0, TABLE_TOP_Z - 0.03]),
        size=1.0,
        scale=np.array([0.86, 0.74, 0.06]),
        color=np.array([0.50, 0.36, 0.23]),
    )
    # 从桌板下表面到地面计算桌腿长度。长方体的中心是两个端点高度的平均值。
    table_underside_z = TABLE_TOP_Z - 0.06
    leg_height = table_underside_z - FLOOR_Z
    leg_center_z = (FLOOR_Z + table_underside_z) / 2
    # enumerate() 给每个 (x, y) 坐标分配编号，供 USD 节点名和 Python 对象名使用。
    for index, (x, y) in enumerate(((-0.12, -0.31), (-0.12, 0.31), (0.62, -0.31), (0.62, 0.31)), start=1):
        FixedCuboid(
            prim_path=f"{root}/Table/Leg{index}",
            name=f"table_leg_{index}",
            position=np.array([x, y, leg_center_z]),
            size=1.0,
            scale=np.array([0.05, 0.05, leg_height]),
            color=np.array([0.24, 0.27, 0.30]),
        )

    # 文件路径和 USD 节点路径是两种路径。AddReference() 把本地文件的默认节点挂到 robot_path。
    robot_path = f"{root}/PiPERAllegro"
    robot_prim = stage.DefinePrim(robot_path, "Xform")
    robot_prim.GetReferences().AddReference(str(ASSET_DIR / "robots/piper_allegro.usda"))

    # 盒子的原点在盒底。盒子资产的底板和四壁已有碰撞设置，可直接引用到桌面高度。
    bin_placement = UsdGeom.Xform.Define(stage, f"{root}/BoxPlacement")
    # * 将 XYZ 元组拆成 Vec3d 的三个位置参数。
    bin_placement.AddTranslateOp().Set(Gf.Vec3d(*BIN_POSITION))
    stage.DefinePrim(f"{root}/BoxPlacement/OpenBin", "Xform").GetReferences().AddReference(
        str(ASSET_DIR / "objects/open_bin/open_bin.usda")
    )

    # 在方块的父节点设置起点和缩放，方块自身的 USD 保留现有物理属性。
    cube_placement = UsdGeom.Xform.Define(stage, f"{root}/CubePlacement")
    cube_placement.AddTranslateOp().Set(Gf.Vec3d(*CUBE_START))
    # Vec3d 接收一个标量时，三个轴都取该值，得到等比缩放。
    cube_placement.AddScaleOp().Set(Gf.Vec3d(CUBE_SCALE))
    cube_path = f"{root}/CubePlacement/DexCube"
    cube_prim = stage.DefinePrim(cube_path, "Xform")
    cube_prim.GetReferences().AddReference(str(ASSET_DIR / "objects/dex_cube/dex_cube_instanceable.usd"))
    # 后面会用 SingleRigidPrim 读取位置和速度，因此这里确认引用的根节点确实是刚体。
    if not cube_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError(f"DexCube rigid body is missing at {cube_path}")

    return robot_path, cube_path
