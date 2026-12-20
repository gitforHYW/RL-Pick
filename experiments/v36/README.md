# V36 持续动作实验

在 RLpick 根目录激活 Issac 环境。实验从方案六 after_lift_30.pt 继续使用已有的抓取权重，冻结原 Actor 和 Critic。训练代码在 experiments/v36/train.py，策略和动作记忆在 src/rlpick/ppo/persistent.py。

## 动作与学习

从 home 开始执行原 Actor。首次稳定抬升时缓存手指命令，保持腕部朝向。之后根据已有的抬升和到盒口标志选取持续动作，每个事件只采样一次。第一个事件学习三维移动速度，第二个事件再选择三维速度和九个手指通道共享的开合偏移。手臂每步的 XYZ 位移上限由 2、2、4 mm 变为 6、6、4 mm。动作通过原 IK 和手指滤波进入 PhysX。

两个事件的高斯均值和标准差用 PPO 裁剪目标更新，每个事件按有效样本整批平均回报作基线。抓取后的搬运持续执行至进入盒口，此后第二个动作持续到回合结束。没有输入手写轨迹或指定速度方向。控制器依赖仿真器给出的事件，速度在两个事件之间保持不变，尚不能根据盒子位置实时纠偏。未在其他桌面布局验证。

每批训练截取 420 步，完整评估保留 732 步。训练时只对实际到达事件的样本更新。搬运回报包含进度、到盒口、保持、失手、脱手和放稳。到盒口后的回报包含脱手、失手、放稳，并对进入后仍夹持时靠近盒心的最佳进度最多给 6 分。成功判定沿用 V35。

## 命令

首次复现实验先生成零均值随机探索记录，然后从抓取检查点训练。已有 V36 检查点可以直接续训，跳过探索记录生成。

```bash
export PYTHONPATH="$PWD/src"
python -u experiments/v36/probe.py
python -u experiments/v36/train.py --updates 12
```

回放和续训分别使用以下命令。续训产生新目录，保留原文件。

```bash
export PYTHONPATH="$PWD/src"
python scripts/play_ppo.py logs/ppo_v36/run_s5ns0njz/model_06.pt --num-envs 36 --episodes 108 --randomize
python -u experiments/v36/train.py --resume logs/ppo_v36/run_s5ns0njz/model_06.pt --updates 6 --seed 317
```

普通 scripts/train_ppo.py 不支持持续动作参数。训练日志的 TRAIN 记录更新前的随机采样，EVAL 记录更新后关闭噪声的评估。四列依次为成功抬升、到盒口、盒内松手和放稳的回合数。评估时每个副本只计第一个回合。
