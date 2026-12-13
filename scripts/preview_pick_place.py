"""启动单环境抓放场景，等方块在桌面落稳后暂停。"""

# argparse 是 Python 标准库，用于解析终端里的 --headless 开关。
import argparse
# sys.path 保存 Python 导入模块时搜索的目录。Path 用于定位项目的 src 目录。
import sys
from pathlib import Path

# SimulationApp 负责启动 Isaac Sim 和底层 Kit。
from isaacsim import SimulationApp


def main() -> None:
    # __doc__ 是文件开头的说明文字，这里作为 --help 的命令介绍。
    parser = argparse.ArgumentParser(description=__doc__)
    # action="store_true" 表示传入 --headless 时 args.headless 为 True，省略则为 False。
    parser.add_argument("--headless", action="store_true", help="验证场景与方块是否落稳，不打开窗口。")
    args = parser.parse_args()

    # __file__ 是当前脚本的路径。parents[1] 定位到 RLpick。
    # 在搜索目录前插入 src，让 Python 可以直接找到本项目的 rlpick 包。
    project_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_dir / "src"))
    # 先启动应用，再导入依赖 Isaac Sim 扩展的场景模块。
    app = SimulationApp({"headless": args.headless})
    from isaacsim.core.utils.viewports import set_camera_view
    from rlpick.sim.scene import BIN_POSITION, CUBE_START, TABLE_TOP_Z, build_scene

    # build_scene() 返回 World、机器人和方块的读写句柄。
    scene = build_scene()
    if not args.headless:
        # eye 是观察相机的世界位置，target 是视线指向的世界位置，单位均为米。
        set_camera_view(eye=[1.15, -0.95, 0.80], target=[0.26, 0.0, 0.10])

    # _ 表示这个循环不使用计数。每轮让物理仿真前进一步。
    # render=not args.headless 让窗口模式同时更新画面，无界面模式仅计算物理。
    for _ in range(240):
        scene.world.step(render=not args.headless)

    # get_world_pose() 返回世界位置和四元数。这里只检查落点，所以用 _ 忽略旋转。
    position, _ = scene.cube.get_world_pose()
    # get_linear_velocity() 返回 XYZ 三轴的速度，单位 m/s。
    velocity = scene.cube.get_linear_velocity()
    # sum(...) 先加各轴的速度平方，** 0.5 再开平方，得到物体速度的大小。
    speed = sum(float(component) ** 2 for component in velocity) ** 0.5
    # NumPy 数组的 position[:2] 取世界 X、Y。用同样的方式算方块相对初始点的水平位移。
    drift = sum(float(current - start) ** 2 for current, start in zip(position[:2], CUBE_START[:2])) ** 0.5
    # position[2] 是方块中心高度。这一范围按缩放后的 DexCube 尺寸给出了桌面支撑的容差。
    above_table = TABLE_TOP_Z + 0.015 < position[2] < TABLE_TOP_Z + 0.035
    # f-string 中 :.4f 表示保留四位小数。打印实测位置，给后续预抓取目标提供参考。
    print(f"机器人已加载：{scene.robot.num_dof} 个可动关节。")
    print(f"方块中心 XYZ（m）：{tuple(round(float(value), 4) for value in position)}")
    print(f"盒底原点 XYZ（m）：{BIN_POSITION}")
    print(f"方块速度：{speed:.4f} m/s，水平漂移：{drift:.4f} m", flush=True)
    # 把高度、速度与水平位移合在一起判断。提前报告失败可以避免把穿桌误认为落稳。
    if not above_table or speed > 0.01 or drift > 0.01:
        raise RuntimeError("方块没有在预期的桌面位置落稳。")

    print("场景检查通过，方块已落稳。", flush=True)
    if not args.headless:
        # pause() 暂停物理时间线。app.update() 仍刷新窗口，用户可以在暂停时转动观察视角。
        scene.world.pause()
        print("场景已暂停，可用鼠标旋转视角。关闭窗口或按 Ctrl+C 退出。", flush=True)
        try:
            while app.is_running():
                app.update()
        except KeyboardInterrupt:
            # Ctrl+C 会引发 KeyboardInterrupt，捕获后交给下面的 app.close() 统一收尾。
            pass

    # 关闭本脚本启动的 Isaac Sim 进程。
    app.close()


# 文件被终端直接执行时才调用 main()；导入模块时仅加载函数定义。
if __name__ == "__main__":
    main()
