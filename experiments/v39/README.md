# V39 单 Actor 蒸馏

从 RLpick 根目录执行。独立验证只需学生权重、仿真环境和 PyTorch，不加载 V38 教师。方块沿 X、Y 各随机 ±3 cm，保持初始朝向，固定盒子。每个副本最多 732 步，首次终止后不再计数。

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Issac
export PYTHONPATH="$PWD/src:$PYTHONPATH"
python experiments/v39/standalone.py logs/v39/agg_16000.pt
```

学生使用 91 维观测。部署需要知道复位时的 XY 偏移，并在每一步保留上一动作。默认环境的 97 列中取前 74 列和第 80 到 94 列（索引从 0 开始），再附加两个初始坐标偏移。输入不含抬升、到达盒口标志。输出为 15 维归一化动作，六个末端轴的固定缩放存在权重文件中。网络输出已经过 tanh。

## 从头复现实验

以下命令会重新生成同名数据、权重、评估文件。先运行上面的环境配置命令。采集和配对验证复用 V38 的场景构造函数，依赖原始 model_10.pt。

```bash
mkdir -p logs/v39
export PYTHONPATH="$PWD/experiments/v38:$PYTHONPATH"
python experiments/v39/collect.py
python experiments/v39/train.py
python experiments/v39/evaluate.py
python experiments/v39/aggregate.py
python experiments/v39/train.py --aggregate
python experiments/v39/standalone.py logs/v39/student_16000.pt
python experiments/v39/standalone.py logs/v39/agg_16000.pt
```

第一轮仅保留教师成功的完整轨迹。第二轮混合控制采样 380 步，教师对访问状态给出动作标签。训练时纳入前 265 步的有效帧和之后已抬升的有效帧。两轮都按抬升前、搬运、进入盒口后三组抽样，单批分别取 2304、1024、768 帧。训练目标为加权动作均方误差，阶段信息仅用于采样。所有结果均基于仿真闭环执行，不涉及 PPO 微调。

## 实测记录

在相同的 1,024 个位置上单独运行 standalone.py，种子 831290。各列为达到该事件的回合数。

| 权重 | 夹持 | 抬升 | 到盒口 | 松手 | 放置 |
|---|---:|---:|---:|---:|---:|
| student_16000.pt | 965 | 905 | 773 | 761 | 754 |
| agg_16000.pt | 902 | 870 | 866 | 866 | 865 |

前一组 512 个位置的配对结果保存在 logs/v39/evaluation.csv，教师完成 503 次，第一轮学生完成 379 次。两批位置使用不同种子。
