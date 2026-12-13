"""Check the local USD assets and PiPER's URDF mesh references."""

# Path 来自 Python 标准库 pathlib。这里用它拼接并检查文件路径。
from pathlib import Path
# ElementTree 是 Python 标准库的 XML 解析器，URDF 文件用 XML 描述机器人。
from xml.etree import ElementTree

# SimulationApp 是 Isaac Sim 的应用入口，启动后才能使用其 USD 模块。
from isaacsim import SimulationApp


# __file__ 是脚本路径。resolve() 转成绝对路径，parents[1] 从 asset_tools
# 回到 RLpick，再用 / 拼接 assets。运行命令时终端可以位于其他目录。
ASSET_DIR = Path(__file__).resolve().parents[1] / "assets"


# main() 是脚本入口，依次检查四份 USD 和一份 URDF。
def main():
    # 参数字典里的 headless=True 表示无界面启动，检查结果通过终端输出。
    app = SimulationApp({"headless": True})
    # try 包住可能因资产缺失、内容无效而出错的操作。
    try:
        # pxr 是 USD 的 Python 接口，须在 Isaac Sim 启动后导入。
        # Usd 负责读取场景节点，UsdGeom 提供几何类型，UsdPhysics 提供物理类型，
        # UsdUtils 提供资产依赖检查等工具。
        from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

        # 字典中的键是用于显示和分支判断的资产名，值是相对于 ASSET_DIR 的入口文件。
        assets = {
            "PiPER": "robots/piper/piper.usd",
            "Allegro Hand": "robots/allegro/allegro_hand_instanceable.usd",
            "DexCube": "objects/dex_cube/dex_cube_instanceable.usd",
            "Open bin": "objects/open_bin/open_bin.usda",
        }

        # items() 返回字典的键值对。for 每次把两项分别解包给 name 和 relative_path。
        for name, relative_path in assets.items():
            # / 把资产根目录和相对路径拼起来，得到当前文件的绝对路径。
            path = ASSET_DIR / relative_path
            # Stage.Open() 读取 USD 文件并组合其引用。str() 把 Path 转成接口需要的文本。
            stage = Usd.Stage.Open(str(path))
            # Prim 是 USD 场景树节点。默认 Prim 是其他 USD 引用这个文件时的默认入口。
            root = stage.GetDefaultPrim()
            # USD 的无效 Prim 在布尔条件里等价于 False。
            if not root:
                # raise 抛出异常。f-string 中的 {path} 会代入当前文件路径。
                raise ValueError(f"{path} has no default prim")
            # API 返回三项，分别是依赖图层、其他资产路径和未解析的依赖。
            # _ 表示前两项在这里不使用，missing 存放需要报错的第三项。
            _, _, missing = UsdUtils.ComputeAllDependencies(str(path))
            # 非空列表在 if 中等价于 True，说明还有文件引用无法解析。
            if missing:
                # FileNotFoundError 表示所需文件不存在或无法通过引用路径找到。
                raise FileNotFoundError(f"{path} has unresolved asset paths: {missing}")

            # PrimRange() 遍历默认节点及其子树。TraverseInstanceProxies() 也遍历
            # 实例中通过代理表示的节点；list() 把迭代结果保存下来，供后面的检查重复使用。
            prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
            # 花括号中只有值时，这里创建的是集合。in 判断资产是否属于两种机器人之一。
            if name in {"PiPER", "Allegro Hand"}:
                # 条件表达式根据资产名选预期值。PiPER 的另两个原夹爪关节是移动关节。
                expected_joints = 6 if name == "PiPER" else 16
                # IsA() 判断 Prim 的 USD 类型。生成器依次给出 True 或 False，
                # sum() 把 True 当作 1、False 当作 0，最终得到转动关节数量。
                revolute_joints = sum(prim.IsA(UsdPhysics.RevoluteJoint) for prim in prims)
                # != 判断实际数量和期望数量是否不同。
                if revolute_joints != expected_joints:
                    # 发生不一致时抛出异常，并同时报告实际值和期望值。
                    raise ValueError(f"{name}: expected {expected_joints} revolute joints, found {revolute_joints}")
                # 关节数量正确，打印检查结果。
                print(f"{name}: {revolute_joints} revolute joints")
            # elif 只在上面的机器人分支未进入时继续判断。
            elif name == "DexCube":
                # HasAPI() 检查节点是否应用了物理刚体属性接口。any() 找到一个就返回 True。
                if not any(prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in prims):
                    # 模型可被打开也可能缺少刚体，所以这里单独验证。
                    raise ValueError("DexCube is missing its rigid body")
                # 刚体检查通过时，前面的依赖检查也已经通过。
                print("DexCube: rigid body and asset dependencies resolved")
            # 前面已经覆盖两种机器人和方块，这里处理开口盒。
            else:
                # 集合推导式仅保留带 CollisionAPI 的 Prim 名称。该接口标记参与碰撞的几何。
                colliders = {prim.GetName() for prim in prims if prim.HasAPI(UsdPhysics.CollisionAPI)}
                # 这些节点名来自 open_bin.usda。四面墙按局部坐标轴的正负方向命名。
                expected = {"Floor", "WallPositiveX", "WallNegativeX", "WallPositiveY", "WallNegativeY"}
                # 先比较碰撞体名字，再用 all() 检查每个预期子节点都能封装为 USD 的 Cube 几何。
                # or 从左到右短路。名字有缺失时，错误已经成立，无需再判断几何类型。
                if colliders != expected or not all(UsdGeom.Cube(root.GetChild(part)) for part in expected):
                    # 报告找到的碰撞体，便于定位缺失或多出的部件。
                    raise ValueError(f"Open bin: expected five box colliders, found {colliders}")
                # 整个盒子通过检查后输出一行确认信息。
                print("Open bin: floor and four walls have box colliders")

        # USD 检查完成后，找到另存的 PiPER 原始 URDF。
        urdf = ASSET_DIR / "robots/piper/piper_description.urdf"
        # parse() 读取 XML。iter("mesh") 遍历所有 <mesh> 标签，包括视觉网格和碰撞网格引用。
        for mesh in ElementTree.parse(urdf).iter("mesh"):
            # attrib 是 XML 标签的属性字典。filename 是相对于 URDF 所在目录的路径。
            path = urdf.parent / mesh.attrib["filename"]
            # is_file() 判断路径是否指向实际文件。
            if not path.is_file():
                # 找不到文件时，用路径作为错误信息并停止本次检查。
                raise FileNotFoundError(path)
        # 只有遍历完所有 mesh 标签并且没有抛出异常，才会执行这一行。
        print("PiPER URDF: all mesh references resolved")
    # 捕获文件相关或内容不符合预期的异常。as error 把捕获到的异常绑定给 error。
    except (OSError, ValueError) as error:
        # SystemExit 接收文本错误信息并以非零状态退出。from error 保留异常原因。
        raise SystemExit(str(error)) from error
    # try 的执行过程无异常时，进入 else 并关闭本次启动的 Isaac Sim。
    else:
        app.close()


# 直接执行文件时 __name__ 为 "__main__"，因此调用 main()。被导入时不会自动启动仿真。
if __name__ == "__main__":
    main()
