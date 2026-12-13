# RLpick

用 PiPER 和右手 Allegro Hand 抓取 DexCube 并放入开口盒。Isaac Sim 5.1.0 负责物理仿真。本项目在 `src/rlpick` 编写场景、任务环境和基于 PyTorch 的 PPO。

## 项目结构

```text
RLpick/
├── assets/
│   ├── robots/
│   │   ├── piper/           # USD、配套图层、原始 URDF 与 STL
│   │   ├── allegro/         # 右手 USD、视觉及碰撞图层、机器人描述图层
│   │   └── piper_allegro.usda # PiPER 与 Allegro 的装配体
│   └── objects/
│       ├── dex_cube/        # 方块 USD、实例网格、纹理
│       └── open_bin/        # 盒子 USD、上游模型、MIT 许可证
├── configs/
│   └── pick_place_waypoints.json # 固定桌面场景的抓放路点和手指目标
├── scripts/
│   ├── preview_pick_place.py # 打开桌面场景并检查方块是否落稳
│   ├── run_pick_place.py    # 执行并验收一次规划抓放
│   ├── train_ppo.py         # 采样、更新策略并保存检查点
│   └── play_ppo.py          # 加载检查点并回放
├── asset_tools/             # 资产生成和验收工具
│   ├── check_assets.py      # 用 Isaac Sim 检查资产
│   ├── build_assembly.py    # 从本地模型生成装配 USD
│   └── check_assembly.py    # 试转腕部，再单独弯曲食指
└── src/rlpick/
    ├── sim/                 # scene.py 搭建单环境，robot_control.py 控制手掌与手指
    ├── envs/                # pick_place_env.py 实现 reset、step、观测、奖励和终止条件
    └── ppo/                 # Actor-Critic、采样、GAE 和 PPO 更新
```

## 资产

| 资产 | 入口 | 来源和使用说明 |
|---|---|---|
| PiPER | `assets/robots/piper/piper.usd` | 来自本机 AgileX Robot Lab，原资产包含平行夹爪。保留 `piper_description.urdf` 和 `meshes/` 作为重建装配体的输入。上游提交为 `b868140eeb1459acefef24a865587ec39a5278c3`。 |
| Allegro Hand | `assets/robots/allegro/allegro_hand_instanceable.usd` | NVIDIA Isaac Sim 5.1 资产库中的 Wonik Robotics 右手模型，16 个转动关节。`allegro_hand.usd` 提供实例引用的视觉和碰撞几何。 |
| DexCube | `assets/objects/dex_cube/dex_cube_instanceable.usd` | 与此前 PiPER Lift 使用同一个 Isaac Sim 资产。新场景应在实例上设置 `(0.8, 0.8, 0.8)` 缩放，以沿用上次的方块大小。 |
| Open bin | `assets/objects/open_bin/open_bin.usda` | 转换自 robosuite 的 `bin1`。保留底板和四壁，XY 缩至原来的 55%，Z 缩至 65%，坐标原点移到盒底。内口约 209 × 264 mm，盒底内表面到上沿约 52 mm。 |

- [PiPER 上游资产](https://github.com/agilexrobotics/robot_lab/tree/b868140eeb1459acefef24a865587ec39a5278c3/source/robot_lab/data/Robots/Agilex/PIPER)
- [Isaac Sim 5.1 Allegro Hand 源 USD](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Robots/WonikRobotics/AllegroHand/allegro_hand_instanceable.usd)
- [Isaac Sim 5.1 DexCube 源 USD](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Props/Blocks/DexCube/dex_cube_instanceable.usd)
- [robosuite 原始盒子模型](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/models/assets/arenas/bins_arena.xml)

## 验证资产

```bash
source /home/hyw/miniconda3/etc/profile.d/conda.sh
conda activate Issac
cd /home/hyw/workspace/isaac/RLpick
python asset_tools/check_assets.py
```

## 检查机械臂和手

`piper_allegro.usda` 在装配层停用了原平行夹爪，把 `Arm/link6` 与手自带的 `Allegro/allegro_mount` 通过固定关节连接。沿腕部局部 +Z 平移 3 mm 是当前的仿真安装值。手掌使用原手模型的安装座到手掌变换。检查脚本验证一个关节树里有 6 个臂关节和 16 个手指关节，并依次驱动腕部和食指。

```bash
python asset_tools/check_assembly.py
# 无窗口检查
python asset_tools/check_assembly.py --headless
```

## 预览桌面场景

位置和初始关节角定义在 `src/rlpick/sim/scene.py`。脚本启动后先让方块在桌面落稳，再暂停时间线以便查看摆放。追加 `--headless` 可以只在终端验证场景。

```bash
source /home/hyw/miniconda3/etc/profile.d/conda.sh
conda activate Issac
cd /home/hyw/workspace/isaac/RLpick
python -u scripts/preview_pick_place.py
```

## 运行规划抓放

```bash
python -u scripts/run_pick_place.py
# 只在终端验证
python -u scripts/run_pick_place.py --headless
```

规划演示使用针对 `scene.py` 默认摆放标定的关节路点，运行时在线性插值后的关节目标之间移动，并根据物理状态检查方块抬升和落箱。手指目标按食指、中指、无名指、拇指排列，每根手指按关节 0～3 排列，角度单位为弧度。方块和盒子移位后需要重新规划路点。

## 单环境强化学习接口

在 `SimulationApp` 启动后导入 `rlpick.envs.pick_place_env.PickPlaceEnv`。`reset()` 返回 `(observation, info)`。`step(action)` 返回 `(observation, reward, terminated, truncated, info)`。成功和失败都设置 `terminated`，回合时间耗尽设置 `truncated`。收到任一结束标志后调用 `reset()` 开始下一回合。

观测是 83 维 `float32` 数组，来自仿真的关节状态、手掌与方块位姿、相对盒子的位置、方块速度、指尖接触力、回合进度和末尾四维阶段独热编码。旧的 79 维检查点需要重新训练。动作是 7 维，范围为 `[-1, 1]`。前三维控制手掌 XYZ 增量，中间三维控制旋转增量，最后一维在张手和实验验证过的捏合姿态之间连续插值。默认每次动作推进 4 个物理步，回合最长 15 秒。

每步根据对准误差、双指接触、抬升历史和盒口位置选择 reach、grasp、transport 或 place。连续两次测到双指接触且方块抬高至少 10 cm 才记录抬升。持续奖励和动作、关节速度惩罚乘以仿真秒数和 0.45，成功一次加 50 分，掉落一次扣 10 分。训练日志的 `phase_steps` 和 `reward_sums` 分别记录这一批的阶段步数和各项累计分数，未触发项省略。成功要求先夹持抬高方块，松手后方块完整落在盒内并静止至少 0.25 秒。规划路点可通过 `step_joint_targets()` 验证相同的成功判定和奖励，PPO 使用 `step()`。

## 训练与回放 PPO

```bash
source /home/hyw/miniconda3/etc/profile.d/conda.sh
conda activate Issac
cd /home/hyw/workspace/isaac/RLpick

python -u scripts/train_ppo.py --headless --updates 200 --rollout-steps 512
```

单个环境连续执行策略动作，每采满一批就计算 GAE，再用裁剪后的策略目标和价值损失更新网络。首版使用纯 PyTorch，损失里省略熵奖励。默认在 CPU 上运行网络，`--device cuda` 可以将网络和优化器放在 CUDA 上。Isaac Sim 仍负责仿真。

每次训练创建独立的 `logs/ppo/run_*` 目录。终端与 `metrics.jsonl` 都记录已完成回合的得分、夹持率、抬升率和放置成功率。该批没有结束回合时，这些值为 `null`。每十次更新和训练结束时会写出检查点，终端会打印完整路径。

回放时，把下面的目录名换成训练输出的路径。回合结束会自动复位。默认每步执行策略均值对应的动作，添加 `--stochastic` 可以按训练时的方式采样，添加 `--headless` 可以只看终端统计。

```bash
python -u scripts/play_ppo.py logs/ppo/run_实际目录名/model_0200.pt --episodes 3
```
