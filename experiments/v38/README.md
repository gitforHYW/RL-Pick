# V38 位置随机化实验

在 RLpick 目录激活 Issac 环境，运行以下命令。新检查点默认在启用 --randomize 时使用方块 XY 各 ±30 mm、盒子 XY 各 ±50 mm。盒子在场景创建时为每个副本独立采样，方块每回合复位时重新采样。原版 V37 默认范围不变。

```bash
export PYTHONPATH="$PWD/src"
python scripts/play_ppo.py logs/ppo_v38/run_bsva1dj_/model_10.pt --num-envs 36 --episodes 108 --randomize
python scripts/play_ppo.py logs/ppo_v38/run_bsva1dj_/model_10.pt --num-envs 36 --episodes 108 --randomize --cube-range-mm 20 --box-range-mm 40
```

## 如何训练和复测

```bash
export PYTHONPATH="$PWD/src"
python -u experiments/v38/train.py
python -u experiments/v38/eval.py logs/ppo_v38/run_bsva1dj_ 10 --size 384 --seed 32589
```

train.py 从 V37 cand5_30.pt 初始化。每批创建 1024 对正负探索样本，复用同一对的局部位置。前三批方块各轴 ±20 mm，后七批 ±30 mm，盒子全程 ±50 mm。每次最多运行 440 个控制步，输出独立目录。eval.py 使用另一组位置配对测试，默认每回合上限 732 步。提供多个批号时，每组位置放入相同数量的原版与各新版副本。日志中编号 0 为 V37。每行四组结果依次对应 6/20、12/30、20/40、30/50 mm。每组五个计数依次为夹持、抬起、到达盒口、松手、放稳。

原抓取网络与持续动作参数冻结，新增线性层仅在每次复位时输入方块和盒子的实际 XY 偏移，调节原始抓取动作偏置 15 维、搬运速度 3 维和到盒口后的速度及手形 4 维。无偏置结构确保零偏移时不引入额外动作。持续动作和原判据沿用 V36。按各组高斯动作的概率比执行 PPO 裁剪更新，使用回合级结果和批均值基线。对抬升前动作使用放稳、抬升和夹持反馈。对搬运使用放稳、到盒口和进度。对放置使用放稳和脱手。没有自动移动到目标的轨迹。

实验使用仿真器提供的初始坐标，不包括相机定位、姿态随机化、随机质量或真实机械臂测试。请勿使用 V36 的 train.py 续训 V38，它不训练新的位置层。

## 冻结放置与抓取热力图

grid.py 评估 run_bsva1dj_/model_10.pt。所有网络均关闭梯度，结束后逐项对照检查点。每个副本从标准姿态出发，关闭探索，只计首个回合。每个方块格点在同一组 20 个盒位上测试。方块中心基准为 (360, -160) mm，盒子基准为 (310, 170) mm，均在桌面局部坐标系中。正 Y 指向盒子所在一侧。随机盒位和等面积分层中心是两次独立实验，请分开解读。

```bash
export PYTHONPATH="$PWD/src"
python experiments/v38/grid.py
python experiments/v38/plot_grid.py
python experiments/v38/grid.py --balanced
python experiments/v38/plot_grid.py --balanced
python experiments/v38/box_effect.py
```

输出位于 logs/ppo_v38/grid 和 logs/ppo_v38/grid_balanced。episodes.csv 的桌面支撑和水平移动是抬升之前的观测，不能单独用来判定失败原因。

后续若要只训练抓取，使用 train.py 的 --grasp-only-from 参数指定 V38 检查点。它只优化位置层前 15 行，后 7 行与持续动作参数不变，搬运和放置阶段不加噪声。原有从 V37 启动的全量位置训练入口仍然保留。
