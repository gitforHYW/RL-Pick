# V40 学生 Actor 奖励续训试验

从 RLpick 根目录运行。保持盒子固定，方块 X、Y 各 ±3 cm，偏航角固定。学生模型和控制尺度与 V39 相同。仿真计分读取首次事件，不使用教师或旧的密集奖励。

- final 只奖励稳定放置 1 分。event 另给首次抓取 0.1 和抬升 0.3 分。
- gae 使用 λ=0.99。mc 使用采样到的折扣回报减 Critic 基线。两者 γ=0.999，均采用 PPO 裁剪目标。
- 双输出 Critic 的两个维度对应两套回报。预训练留出 205/1024 个完整回合验证，续训时共享四组经验拟合两个目标，因此不同组的价值估计存在耦合。
- 训练每组每轮采样 256 条首回合，400 步边界按终止处理。正式评估完整运行至成功、失败或 732 步。
- 第 3、6 轮在 128 个位置上筛选。compare.py 单独测试末轮四组及 V39 基线。check.py 比较入选模型和之前 V39 的 1024 位置记录。
- 训练会写入同名文件。保存的 Actor 权重可以直接交给 V39 standalone.py，Critic 仅供训练。未保存优化器状态。

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Issac
export PYTHONPATH="$PWD/src:$PWD/experiments/v39:$PYTHONPATH"
python -u experiments/v40/run.py
python -u experiments/v40/compare.py
python experiments/v39/standalone.py "logs/v40/$(cat logs/v40/selected.txt).pt"
python experiments/v40/check.py
```
