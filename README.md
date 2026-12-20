# RLpick

用 PiPER 和右手 Allegro Hand 抓取 DexCube 并放入开口盒。Isaac Sim 5.1.0 负责物理仿真。本项目在 `src/rlpick` 编写场景、任务环境和基于 PyTorch 的 PPO。

## V38 固定盒位里程碑

Git 标签为 `v38-fixed-box`。在 Isaac Sim 5.1.0 中，盒子固定在桌面局部坐标 (0.3475, 0.1900, 0) m。方块每回合从标称位置开始，X、Y 各随机偏移 ±30 mm。512 个环境各计首回合，510 次抬升（99.61%），506 次稳定放置（98.83%）。详见 [逐环境结果](experiments/v38/fixed_box_512.csv)。GPU 仿真复测可能有波动。

在 RLpick 根目录激活 Issac 环境后运行以下命令。检查点已随本版本保存。

```bash
python scripts/play_ppo.py logs/ppo_v38/run_bsva1dj_/model_10.pt --num-envs 9 --episodes 180 --randomize --fixed-box
```

复测时使用以下命令，每个环境只统计第一个回合。

```bash
python scripts/play_ppo.py logs/ppo_v38/run_bsva1dj_/model_10.pt --headless --randomize --fixed-box --num-envs 512 --first-only
```

训练与热力图见 [V38 实验说明](experiments/v38/README.md)。本版本保留了 V38 训练所用的 V37 起点。更早的实验脚本可能依赖未归档的历史检查点。

## V35 单策略抓取、搬运和放置

在 Issac 环境下用 V34 第 42 轮初始化，保留 97 维观测与 15 维动作，重建 Adam。续训 V35 时可将 --initialize-from 改为 --resume。旧 --opposed-lift 仍是抬升专项。

```bash
python -u scripts/train_ppo.py --carry-place --headless \
  --initialize-from logs/ppo_v34_home/run_fp6c6naj/model_0042.pt \
  --num-envs 512 --rollout-steps 32 --minibatch-size 2048 \
  --learning-rate .000005 --target-kl .003 --max-episode-steps 180 \
  --updates 12 --save-every 2 --eval-every 12 --seed 17 --log-dir logs/ppo_v35_home
```

每次评估后重新采样前，先用当前策略分 32 组从 home 错开出发。预热轨迹不进入 PPO，首批跨预热边界的回合收益只统计后半段。比较模型请看独立回放。评估时若抬升率比本次训练的峰值下降超过 10 个百分点，就恢复受保护的策略和 Adam 状态。被拒绝的候选结果记录在 rejected_evaluation，evaluation 是实际保存模型的结果。

抬升后到盒口前，有效夹持每步加 0.02，最多 60 步共 1.2 分。连续三步失去对捏且方块净空低于 1 cm 或下降速度超过 0.25 m/s，扣 2 分，每回合至多一次。有效投放区内免扣。

全部从 home 开始，基础 180 加 552 步，共 732 步。课程名称仅表示当前考核目标。每关都可尝试放置，抬升后继续；只有放稳、掉桌或超时结束。观察 evaluation 中的 lift_rate、over_rate、release_rate、place_rate，依次为曾抬升、到达盒口、盒内脱手和稳定放置率。回放命令为 `python scripts/play_ppo.py 检查点路径 --num-envs 4 --episodes 12 --randomize`。

对向位置项改为四次方。方块离桌不足 3 mm、超过起始点 25 mm 后按每步真实 XY 路径长度扣分，滤掉每步 0.03 mm，最大每步扣 0.028，有效对捏时减免 80%。首次抬升奖励 8，带物接近盒口累计最多 24，进入盒口上方 8，盒内脱手 4，放稳 40。进度不因往返重复得分。逻辑见 src/rlpick/envs/transport.py。

## V31 近距离协同包围

掌心误差达到 10 cm 时手指接近分关闭，降到 3 cm 时完全开启。拇指和三根普通指分别按对向角度和距离评分，平均后做折扣差分。连续对捏 15 步内包围分逐渐退出。远处自然手形惩罚每步最多 0.001。沿用 V30 的映射、标准差、home 起点和其余奖励。从零训练，不加载旧模型。

```bash
python -u scripts/train_ppo.py --forward-lift --headless --num-envs 256 --rollout-steps 12 --minibatch-size 512 --max-episode-steps 180 --learning-rate .0003 --updates 500 --save-every 50 --eval-every 124 --seed 17 --log-dir logs/ppo_v31_home
```

## V28 历史四指相对位置实验

V28 在原有 80 维观测末尾追加食指、拇指、中指、无名指的指腹中心相对方块中心的 XYZ，单位为 10 cm。Actor 和 Critic 都读取 92 维输入。四项环境惩罚相对 V27 再减半。只从 home 开始，保持原有 15 维增量控制。历史模型用 play_ppo.py 回放，V28 检查点仅用于回放。

## V27 历史方块中心升高奖励实验

用 `python experiments/v27/check.py 运行目录` 对同一目录中的模型做网格复测，然后用 `python experiments/v27/report.py 运行目录` 汇总为 report.md。两个工具会更新对应的 grid.csv 和 report.md。

## V26 历史抓取抬升实验

只对持续撑桌扣分。首次连续达到 5 N 的前三步不扣分，第 4 至 12 步线性加重。力从 5 N 至 50 N 线性计入，每步扣分上限为 0.01。低于 5 N 当步不扣分，计时每步消退两格。仅更改撑桌扣分，原夹持判定与推块惩罚保留。

掌心与手指的接近进度改用线性和二次项的组合，远处每毫米收益更大，越靠近目标收益越小。标准起点到零误差的进度总量不变。折扣差分仍会扣除已取得进度的时间成本，因此非常慢的移动可能得到负分。V24 和 V25 历史模型回放沿用对应公式，新训练从零开始或从 V26 续训。

训练、独立评估和回放都只从标准姿态 `home` 出发，手指自然展开。课程只切换接近、夹持、抬升三个考核目标。各关沿用原标准起点的额外 192 步，基础 180 步时共 372 步。每轮采样 12 步时，每 31 轮以及训练结束时独立评估。旧 V24 检查点也按新起点回放，其权重仍包含混合起点的学习历史。

历史混合起点数据可查看 [实验设计和数据说明](experiments/v24/README.md)。离线报告在 `logs/audit24/report.html`，原始动作和真实物理轨迹也在该目录。从 RLpick 目录和 Issac 环境启动以下命令，可以运行 8 轮标准起点训练入口测试。

```bash
python scripts/train_ppo.py --forward-lift --headless --num-envs 128 \
  --rollout-steps 12 --minibatch-size 512 --max-episode-steps 180 \
  --updates 8 --save-every 4 --learning-rate 0.0003 --seed 17 --log-dir logs/ppo_v26_home
```

训练只使用一个从零初始化的 PPO，不导入动作库。继续训练时追加 `--resume V26检查点路径`。查看独立回放的 evaluation.by_start、grasp_rate、lift_rate 和 table_rate。训练输出的 current_goal_rate 只代表本关结束时的达标率。以下旧版本用于历史复现。

## V23 分步拉远起点

在 Issac 环境下从第 49 轮权重开始训练。使用新的 Adam 优化器，更新编号从 1 开始。要恢复 V23 训练，把下面的 `--initialize-from` 和路径换成 `--resume V23检查点路径`。

```bash
python scripts/train_ppo.py --fine-lift --headless --num-envs 256 --rollout-steps 12 \
  --initialize-from logs/ppo_v22_lift/run_4e1muea4/model_0049.pt \
  --max-episode-steps 72 --learning-rate 0.00001 --updates 16 --save-every 4 \
  --log-dir logs/ppo_v23
```

每次训练复位以 30% 的概率复习 close，其余从当前难度开始。难度顺序为 2mm、5mm、10mm、15mm、20mm、short、mid、home。毫米数对应相对 close 的近似手掌增高量，short 约为 28 mm。插值只用于准备静态起点，运行中仍由一个 PPO 给出全部动作。

接近误差是手掌与方块的相对位置偏离 close 参考值的距离。最初 10 厘米范围内每缩短 1 毫米得 0.02 分，远离同样距离扣 0.02 分。连续有效对捏三步后关闭此项。夹持计时和抬升标准沿用 V22。

每隔至少 8 次更新以及训练结束时各进行一次独立测试。测试中不加探索噪声，两组各占一半，固定随机种子，测试样本不参与训练。查看 metrics.jsonl 的 evaluation 字段。close_rate 至少 80% 且 current_rate 至少 60% 才会进入下一个起点。mean_descent_mm 是当前起点各回合手掌最大下降量的平均值。高成功率本身不能证明策略学会了主动下降。

```bash
python scripts/play_ppo.py 检查点路径 --lift-start 2mm --randomize --num-envs 4 --episodes 12
```

晋级时保存的课程指向下一关，回看已评估难度请显式指定 --lift-start。每关的 best_起点名.pt 链接优先保留复习达标且新起点成功率最高的已评估模型。

## V22 自主抓取和抬升

在 Issac 环境中，从 RLpick 目录启动。训练只使用一个 PPO。四个起点依次是 close、short、mid、home。前三个起点预设手形，最后从自然姿态出发。方块始终从桌面开始，运行时没有自动对准、闭合或抬升。盒子留在场景里，不给策略提供盒子位置，也不参与评分。

```bash
python scripts/train_ppo.py --pick-lift --headless --num-envs 512 --rollout-steps 12 \
  --max-episode-steps 72 --learning-rate 0.0004 --updates 40 --save-every 5 \
  --log-dir logs/ppo_v22_lift
```

用同一条命令追加 `--resume 检查点路径` 可续训，更新次数按新增轮数计算。每次运行新建输出目录。手指动作现在是目标角度增量，旧的绝对角度模型只能按旧方式回放。

```bash
python scripts/play_ppo.py 检查点路径 --lift-start close --num-envs 4 --episodes 12 --randomize
```

默认按检查点保存的课程回放，关掉探索噪声。指定 `--lift-start home` 可以检验自然起点。随机位置的 XY 半宽分别为 1、3、6、10 毫米。后三关额外给 48、96、300 步接近时间。

查看 `metrics.jsonl` 中的 `balanced_lift_rate`。每个环境只统计一票，等所有环境结束各自的回合再计算，避免提前结束的成功样本占比过高。至少 128 票且成功率达到 60% 才增加距离。通过要求拇指与其他手指相向夹持连续 15 步，最后 6 步方块最低点离桌至少 10 厘米，手撑桌达到 5 N 会中断计数。单步为 1/30 秒。训练时有探索噪声，最终效果以独立回放为准。

控制、观测和计分见 `src/rlpick/envs/pick_lift_env.py`，计时和晋级见 `src/rlpick/envs/lift_course.py`。

## 单策略抓放训练

在 RLpick 根目录运行。新实验用 `--unified`，下文其他模式用于复现早期实验。

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Issac
cd ~/workspace/isaac/RLpick
python -u scripts/train_ppo.py --unified --headless --num-envs 128 --rollout-steps 32 \
    --max-episode-steps 450 --updates 300 --learning-rate 0.0001 --save-every 25 \
    --log-dir logs/ppo_unified_v21_hand9
```

### V21 分开设置手臂和手指探索

统一任务的折扣因子为 0.997，GAE 的 λ 保持 0.95。机械臂六维初始标准差为 0.6，九维手指初始标准差为 0.08，后续都由 Adam 学习。日志中的 `hand_std` 按动作 6～14 的顺序记录更新后的标准差。XYZ 继续使用 0.95 的时间相关系数。

保留 V20 控制器和 V17 奖励。V21 的 `--resume` 要求探索配置和折扣一致，旧模型仍可回放。用 `--initialize-from` 迁移旧版同接口权重时重设手部噪声。做对比实验时请从零训练。

### V20 关节约束逆运动学

统一任务在 `src/rlpick/sim/constrained_ik.py` 中求解有界阻尼最小二乘。六个关节共享一个末端目标。某个关节到达可行区间端点后，其余关节重新分担误差。每次最多执行 10 次活动集迭代，输出始终在允许区间内。不可达的位姿可能仍有跟踪误差。

未叠加重力补偿的关节目标每步最多变化 0.12 rad，同时尽量保持与实测位置的偏差不超过 0.12 rad。若外力造成约束冲突，优先遵守机械限位和步长约束。叠加重力补偿后的驱动目标仍按机械限位检查。统一任务将关节树的位置求解迭代数从 16 提高到 64，减小接触时的实际关节越界。资产文件保持原样。

新检查点保存 `controller_version=20`。V19 及更早的模型回放沿用旧控制器与原物理解算精度。跨控制器请从零开始训练。V20 实验的 PPO、探索和奖励分别沿用 V19、V18、V17。执行 `PYTHONPATH=src python -m unittest discover -s tests` 可复测 V19 第 125 轮第 25 步的反向位移问题。

### V19 控制动作饱和

统一任务从零训练时，Actor 输出层使用增益 0.01 的正交初始化，偏置为 0。Adam 学习率默认 0.0001，Actor 和 Critic 共用。V19 实验沿用 V18 探索和 V17 奖励。加载权重会覆盖初始值，本轮对比请从零开始。

只在 PPO 更新时给损失加上每样本 0.01 × Σ max(|μᵢ| − 1.5, 0)² 的批均值，μ 为 15 维原始策略均值。日志中 `mean_penalty` 已乘权重。每次更新前，`xyz_saturation_rate` 按 XYZ 记录 |tanh(μ)| > 0.95 的比例，`sampled_xyz_saturation_rate` 使用带噪声的实采动作。旋转与手指分别记录组内平均饱和率。

### V18 连续探索

V18 实验使用 V17 奖励。六个机械臂动作在 tanh 前的初始标准差为 0.6，XYZ 每步最大指令为 6、6、8 mm。旋转和手指继续独立采样。XYZ 噪声相邻两步的相关系数为 0.95，回合第一步从独立噪声开始。跨采样批次保留历史，终止或超时只重置对应环境，晋级则全部重置。

PPO 用上一帧观测和未压缩的 XYZ 动作重算条件概率。当前策略在两帧的均值分别为 μ、μ_prev，上一帧原始动作为 u_prev。连续帧采样均值为 μ + ρ × (u_prev − μ_prev)，标准差为 σ × √(1 − ρ²)。首帧取 ρ = 0。历史只用来计算分布，不扩充网络输入。

日志里查看 `exploration.version`、`xyz_std` 和 `table_support_rate`。回放从检查点恢复控制步长，默认关闭噪声，加 `--stochastic` 可观察随机探索。V17 及更早的检查点保留原步长。

### 统一策略接口 v4

Actor 和 Critic 共用 80 维输入。训练、复位和回放都使用 `src/rlpick/envs/policy_io.py` 的固定尺度转换。下表采用 Python 左闭右开切片。

| 列 | 内容 | 处理 |
|---|---|---|
| 0:12 | 机械臂六个关节角和角速度 | 角度除以 π，角速度用 tanh(ω / 3) |
| 12:44 | 四指十六个实际关节角和角速度 | 角度除以 π，角速度用 tanh(ω / 5) |
| 44:55 | 手掌四元数、方块中心减手掌位置、方块四元数 | 四元数 wxyz，位置除以 0.30 m |
| 55:59 | 方块线速度、最低点离桌高度 | tanh(v / 0.5)，高度除以 0.10 m |
| 59:74 | 上一步动作 | 原值 |
| 74:77 | 释放目标减方块中心 | 除以 0.30 m |
| 77:80 | 三阶段独热编码 | 原值 |

位置及高度缩放后限制在 ±2。指腹位置和接触力只用于环境内部。动作 0～5 控制机械臂末端位姿增量，后九维分别在指定角度范围内直接给出绝对目标，每个关节每步最多改变 0.12 rad。普通手指侧摆固定为零。

| 动作下标 | 功能 | 关节 |
|---|---|---|
| 6、7 | 食指近端、远端 | index_joint_1、联动的 2 和 3 |
| 8、9 | 中指近端、远端 | middle_joint_1、联动的 2 和 3 |
| 10、11 | 无名指近端、远端 | ring_joint_1、联动的 2 和 3 |
| 12、13 | 拇指近端、远端 | thumb_joint_2、thumb_joint_3 |
| 14 | 拇指对掌 | thumb_joint_0 和 1 协同 |

自然与预备姿态只用于复位。放置时去掉旧手形开度条件，由四指与方块的接触力均不超过 0.05 N 判断释放，仍需通过入盒和静止检查。

### V17 三关课程

从零训练一个 Actor 和一个 Critic。每批更新后，累计至少 100 个已结束的标准起点回合，当前目标达标率达到 60% 才晋级。晋级时保留网络和 Adam，重开回合，清空考核统计。未通过则重新统计一窗。

| 关卡 | 起点 | 本关结束目标 |
|---|---|---|
| grasp | 70% 标准，30% 附近张手，附近方块 XY 各随机 ±1 cm | 双指相向接触连续 15 步（0.5 秒），且最后至少 3 步方块最低点离桌 ≥1 cm |
| lift | 全部标准 | 先抓稳，再持物抬高 10 cm |
| place | 全部标准 | 先抓稳并抬高，再松手，方块完整落入盒内并静止至少 0.25 秒 |

奖励借鉴 [NVIDIA AllegroKuka](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/allegro_kuka/allegro_kuka_base.py#L760-L898)。表中系数针对本项目重新选择，距离使用米，速度使用 rad/s。各项在 `reward_sums` 中按整批求和。

| 阶段 | 名称 | 每步计算 |
|---|---|---|
| 抓取 | reach | 0.01 × exp(−10d)，每步按当前距离计分 |
| 抓取 | pinch | 连续有效夹持纪录每增加一步得 0.05，累计上限 0.5 |
| 抓取 | early_release | 夹持满 5 步后连续丢失 3 步扣 0.5，同一次丢失只扣一次 |
| 抓取 | height | 连续 3 步有效夹持期间最低净空刷新纪录，每毫米加 0.5，低于 0.25 mm 忽略，上限 10 mm |
| 抬升 | height | 相对静止初始高度的方块中心高度刷新纪录，每厘米加 0.5。以通过抓取时的高度为起点，封顶 10 cm |
| 抓取、抬升 | grasp_bonus、lift_bonus | 通过抓取验证加 5，完成抬升加 10，各一次 |
| 放置 | transport | 从完成抬升的位置起，方块到释放点距离刷新最短纪录且有效夹持时，每缩短 1 cm 得 0.3，脱手时也更新纪录以免补领 |
| 放置 | release_bonus | 从有接触到四指均脱离、最近 3 步内曾有效夹持、方块投影完整在盒口内且底部高于盒沿 0～5 cm，首次满足加 3 |
| 放置 | place_bonus | 稳定入盒加 20 |
| 全程 | velocity、failure、table_collision | 机械臂、手指关节速度绝对值之和分别乘 −0.00015 和 −0.000015，失败扣 5，超时无额外扣分，桌面扣分见下文 |

d = 0.35 × max(掌心距 − 0.14, 0) + 0.65 × (拇指距 + 最近普通指距) / 2。距离均相对方块中心。靠近后停留仍有正分，退远后每步收益下降。进入抬升阶段后停止发放接近奖励。

有效夹持需要拇指与食指、中指、无名指中的至少一根接触力都大于 0.05 N，方向余弦不大于 −0.70，且没有撑桌。每指取受力最大的连杆。抬升中连续丢失 3 步、放置时失去夹持并落回初始高度附近（低于初始中心高度加 8 mm）或方块掉到桌下均判失败。各环境复位时清空历史纪录。

上方命令按 128 × 32 × 300 采集 1228800 步。每 25 轮查看标准起点的接近、夹持和过关率。旧版模型仅可回放，`--resume` 需要同版奖励、探索配置和策略接口。

### 手与桌面的接触

每个控制步采四次 PhysX 接触力，分别求同一副本中手掌、手指和手部安装座与桌板的受力大小之和，再取四次采样的最大值 F。方块与桌板、手与方块之间的接触均不计入 F。三个阶段每步额外扣除 `k × clamp((F − 2) / 48, 0, 1)`。每个副本单独记录连续 F ≥ 5 N 的控制步数 N，低于阈值或复位就清零。`k = 0.003 + 0.027 × clamp((N − 5) / 10, 0, 1)`，前五步轻扣，第十五步达到上限。F 达到 5 N 时清零连续夹持时间，该步也不能取得抬升或搬运进展分。阈值是当前仿真的训练参数。

`table_support_rate` 是本批所有环境步中 F ≥ 5 N 的比例。`blocked_pinch_steps` 是双指相向接触同时撑桌的环境步数。`table_peak_n` 为本批峰值（N）。旧模型回放按新版规则计分。

标准起点抓取阶段的 `home_both_pads_near_rate` 和 `home_pinch_step_rate` 分别统计拇指与至少一根普通指均进入 6 cm 范围、有效相向夹持的步数比例。`home_best_clearance_mm` 是本批观测到的回合最高有效净空（上限 10 mm）。

看日志中的 `course_goal` 和 `home_goal_rate`，后者只统计本批完成的标准起点回合，没有样本时为 `null`。`mean_episode_success` 仅统计最终入盒。接口 v4 续训追加 `--resume 检查点路径`。旧版 43、53、93 和 99 维模型可按原始观测和动作回放。切换到 80 维需从零训练。`--no-curriculum` 直接练完整任务。

`python scripts/play_ppo.py 检查点路径 --episodes 3` 从标准起点回放检查点所在关卡。可加 `--randomize` 做随机测试。早期统一模型按当前完整任务规则回放。执行 `PYTHONPATH=src python -m unittest discover -s tests` 检查课程和奖励。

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
│   ├── pick_place_top_grasp_waypoints.json # 手背朝上的规划抓放路点
│   └── pick_place_waypoints.json # 原侧抓路点，供现有 PPO 使用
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
    ├── envs/                # 单环境演示与 CUDA 并行抓放环境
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
# 回看原侧抓演示
python -u scripts/run_pick_place.py --plan side
```

默认演示从机械臂朝正前方、手指自然弯曲的姿态开始。机械臂先转到方块上方，再调整手指形状并向下接近。脚本检查起始和夹持时手背与竖直向上的夹角是否在 30° 内，以及方块是否抬升并落稳在盒内。规划路点按 `scene.py` 的默认摆放标定，方块或盒子移位后需要重新规划。手指目标按食指、中指、无名指、拇指排列，每根手指按关节 0～3 排列，角度单位为弧度。

## 单环境强化学习接口

在 `SimulationApp` 启动后导入 `rlpick.envs.pick_place_env.PickPlaceEnv`。`reset()` 返回 `(observation, info)`。`step(action)` 返回 `(observation, reward, terminated, truncated, info)`。成功和失败都设置 `terminated`，回合时间耗尽设置 `truncated`。收到任一结束标志后调用 `reset()` 开始下一回合。

观测是 83 维 `float32` 数组，来自仿真的关节状态、手掌与方块位姿、相对盒子的位置、方块速度、指尖接触力、回合进度和末尾四维阶段独热编码。旧的 79 维检查点需要重新训练。动作是 7 维，范围为 `[-1, 1]`。前三维控制手掌 XYZ 增量，中间三维控制旋转增量，最后一维在张手和实验验证过的捏合姿态之间连续插值。默认每次动作推进 4 个物理步，回合最长 15 秒。

每步根据对准误差、双指接触、抬升历史和盒口位置选择 reach、grasp、transport 或 place。连续两次测到双指接触且方块抬高至少 10 cm 才记录抬升。持续奖励和动作、关节速度惩罚乘以仿真秒数和 0.45，成功一次加 50 分，掉落一次扣 10 分。训练日志的 `phase_steps` 和 `reward_sums` 分别记录这一批的阶段步数和各项累计分数，未触发项省略。成功要求先夹持抬高方块，松手后方块完整落在盒内并静止至少 0.25 秒。规划路点可通过 `step_joint_targets()` 验证相同的成功判定和奖励，PPO 使用 `step()`。

## 并行训练的课程和奖励

训练用 `src/rlpick/envs/parallel_pick_place_env.py`。启动时执行一次已有抓取路点，为每个环境记录五种物理状态，之后按各自回合的结束标志单独复位。

| 日志分组 | 起点 | 主要观察指标 |
|---|---|---|
| home | 原始关节角 | 完整任务成功率 |
| near | 张手，夹持中心距方块约 5 cm | 对准与抓取 |
| aligned | 已对准，仍张手 | 自主闭合和抬升 |
| held | 已建立双指接触，方块仍在桌上 | 保持与抬升 |
| lifted | 稳定夹持，方块已抬高至少 10 cm | 搬运和放置 |

默认前 25% 的训练进度让五种起点各占约五分之一，随后线性增加原位概率。进度达到 80% 时，所有新回合从原位开始。进行中的回合会自然结束。`--no-curriculum` 可以全程从原位训练。回放默认从原位开始。

并行奖励按夹持点到方块的距离给粗细两项接近分，另按距离减少量每厘米加 0.04 分，远离时扣回。姿态和张手奖励随距离衰减。靠近且对准后，使用实际手指关节角奖励闭合，结合双方接触力和真实抬升高度计分。双指接触力都超过 0.05 N 且连续 3 步才算稳定夹持。稳定夹持后，方块每向盒心水平靠近 1 cm 加 0.12 分，远离则扣回。夹持抬高 10 cm 后开始搬运，最后引导下降、释放和静止。放置成功加 50 分，掉落扣 10 分。

日志的 `by_start` 按回合起点统计稳定接触率、抬升率和成功率。`mean_episode_grasped` 排除 held 和 lifted 组，`mean_episode_lifted` 排除 lifted 组。整体成功率包含所有起点。评估完整任务时看 `by_start.home.success_rate`。没有对应回合结束的轮次显示 `null`。

俯抓方案的稳定接触还要求两指施力方向相向，夹角至少约 134°。相邻面接触不给夹持分，未夹住时推着方块在桌面上滑动会扣分。搬运进展分从夹持抬高 10 cm 后开始计算。

## 训练与回放 PPO

```bash
source /home/hyw/miniconda3/etc/profile.d/conda.sh
conda activate Issac
cd /home/hyw/workspace/isaac/RLpick

python -u scripts/train_ppo.py --headless --grasp-plan top --num-envs 256 --updates 200 --rollout-steps 32
```

这条命令在同一个 Isaac Sim 物理场景中创建 256 个环境，在 CUDA 上运行物理、批量逆运动学、四阶段奖励和 PPO。每轮采样数为 `--num-envs × --rollout-steps`，这里是 8192。GAE 先按环境各自计算，再将样本合并更新共享策略。可用 `--device cpu --num-envs 1` 调试。

`--grasp-plan top` 启用新版俯抓参考和课程快照。完整回合从机械臂朝前、手指自然弯曲的姿态开始。第七维动作的 `-1`、`0`、`+1` 分别对应自然手形、张手准备和捏合，中间值做线性插值。省略该参数时使用旧侧抓方案。检查点记录方案，回放会自动读取，续训需指定同一方案。

在俯抓命令中加入 `--lift-only` 可以先练抓取和抬升。每个回合从手已对准、手指张开的状态开始，策略负责闭合和抬升，夹着方块升高 10 cm 并保持 0.1 秒后结束。控制器保留关节目标，零位移指令会保持该目标。日志看 `by_start.aligned.success_rate`，回放也会从同一对准起点开始。

对比抬升奖励时，可以同时加上 `--lift-only --simple-lift-reward`。精简版只给首次稳定夹持、高度刷新和抬升成功三项奖励，使用相同的起点和终止判定。检查点记录该选项，回放会自动读取。

抬升练习通过后，可使用 `--approach-lift --initialize-from <抬升检查点>` 开始下一阶段。读取上一阶段的策略和价值网络权重，重新建立优化器。训练保留自然起点、近距离起点和已对准起点，比例约为 55%、25% 和 20%。回放统一从自然起点开始。看 `by_start.home.success_rate` 判断策略是否完成了完整的接近、夹持和抬升。

### 分开训练接近与抬升

`scripts/train_approach.py --lift-checkpoint <已对准起点的 PPO 检查点>` 使用规划轨迹生成七维控制动作标签，训练从自然姿态张手接近的网络。先学习教师轨迹，再给网络自己到达的状态补采教师标签。检查点包含接近网络和冻结的抬升 PPO，保存在 `logs/approach_handoff/`。

`scripts/play_approach_lift.py <检查点路径>` 从自然姿态做确定性回放。接近策略负责完成对准。达到交接条件后，切换到 PPO 自主闭合及抬升。可加 `--headless --num-envs 16 --episodes 16` 批量验收。

加 `--lift-checkpoint <抬升检查点>` 可在完整回放中替换抬升策略。窗口回放结束会停在最后一帧，`--episodes 1` 可以只播放一次。单独用 `play_ppo.py` 打开抬升专项检查点时，每个回合都会直接复位到对准位置。

`train_ppo.py --grasp-plan top --align-only` 从自然起点用 PPO 训练自主对准。每步动作都由 PPO 输出。参考姿态只用于计分和成功判定。成功要求在方块附近达到位置、朝向、张手、停稳等条件，并连续保持四步。可用 `play_ppo.py` 单独回放对准，或把对准和抬升两个 PPO 检查点分别传给 `play_approach_lift.py` 做完整回放。

### 单策略完成完整任务

`train_ppo.py --grasp-plan top --full-task` 在同一回合内训练张手接近、夹持、抬升、搬运和放置。每个回合从自然起点开始，阶段只影响奖励与观测。所有动作由一个 Actor 输出，途中不会复位、切换模型或执行路点。可用 `--initialize-from <自主对准 PPO 检查点>` 初始化同一个网络，再按完整任务奖励更新其全部权重。最终用 `play_ppo.py <完整任务检查点>` 回放，只需加载一个文件。完整成功要求方块曾被稳定夹持抬高，释放后完整落在盒内并静止。

加 `--self-curriculum` 时，训练从策略自己已到达的对准或抬升状态补练，保留自然起点。这些状态只用于新回合的复位，不提供动作标签。回放关闭训练起点采样，始终从自然姿态开始。

追加 `--resume 检查点路径` 可恢复网络、Adam 动量、轮数和总采样数。`--updates` 表示新增轮数，学习率和回合上限使用本次参数。续训从新回合开始，课程按本次新增轮数重新安排。

每次训练创建独立的 `logs/ppo/run_*` 目录。终端与 `metrics.jsonl` 都记录已完成回合的得分、夹持率、抬升率和放置成功率。该批没有结束回合时，这些值为 `null`。`rollout_steps_per_second` 统计采样吞吐，`train_steps_per_second` 包含 PPO 更新耗时。每十次更新和训练结束时会写出检查点，终端会打印完整路径。

回放时，把下面的目录名换成训练输出的路径。回合结束会自动复位。默认每步执行策略均值对应的动作，添加 `--stochastic` 可以按训练时的方式采样，添加 `--headless` 可以只看终端统计。

```bash
python -u scripts/play_ppo.py logs/ppo/run_实际目录名/model_0200.pt --episodes 3
# 在 GPU 仿真里同时观察四个环境，统计最先结束的八个回合
python -u scripts/play_ppo.py logs/ppo/run_实际目录名/model_0200.pt --num-envs 4 --episodes 8
```
