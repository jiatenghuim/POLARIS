# Off-Policy UGR-DQN

本项目实现用户提出的 Off-Policy UGR-DQN，以及 DQN、Double DQN 两个必要基线。原有 SAC/POLARIS、GraphSAGE 教师、状态学生蒸馏和 MuJoCo 配置已移除；保留原仓库的模块划分、文件头、类/方法注释、YAML 配置和 Administrator/Recorder 风格。

已完整阅读仓库内 [UGR.pdf](UGR.pdf)（6 页）。原文 III-A/B/C 的跨轨迹高斯核、两层对称 GCN、Beta 状态最优性和双价值混合是本实现的出发点；原文 V 中提出的 off-policy 分布偏移、虚假连边和评分规则问题，通过下面的修改进行实验研究。本项目不声称复现原论文的 PPO 实验结果。

## 环境与运行

使用现有 `durnd` conda 环境，Python 3.10+、CUDA 版 PyTorch。本机为 RTX 4060 8GB。SwanLab 使用当前验证的最新版本 `0.10.6`；默认 `project=ugrdqn`，`workspace=wuzhe49`，所有配置继承这两个值。

```bash
conda activate durnd
python -m pip install -r requirements.txt
python -m pip install --upgrade swanlab

# MiniGrid DoorKey 完整配置；云端记录前先 swanlab login
python Main.py --config Cfgs/MiniGrid.yaml --device cuda:0

# Atari Breakout；可通过 --env-id ALE/Pong-v5 等切换游戏
python Main.py --config Cfgs/Atari.yaml --device cuda:0

# MultiRoom
python Main.py --config Cfgs/MultiRoom.yaml --device cuda:0
```

`MultiRoom.yaml` 当前使用真正的四房间 `MiniGrid-MultiRoom-N4-S5-v1`。
MiniGrid 3.1.0 中旧的 `N4-S5-v0` 为兼容历史行为实际仍是六房间；不存在
`MiniGrid-MultiRoom-N4-v0`。运行标准六房间任务请显式增加
`--env-id MiniGrid-MultiRoom-N6-v0`。每次运行的 `environment.json` 记录实际房间数、
房间尺寸和内外回合上限，启动时也会打印 MultiRoom 的实际参数。

`Main.py` 和 `Run_GPU.py` 均在初始化 CUDA 前预加载可用的 Triton，规避现有 `durnd` 环境的原生库加载顺序崩溃。明确请求 `cuda:0` 时若 GPU 不可用会报错，避免静默改用 CPU。

短运行与基线：

```bash
SWANLAB_MODE=offline python Main.py --config Cfgs/MiniGrid_Smoke.yaml --device cuda:0 --no-progress
SWANLAB_MODE=offline python Main.py --config Cfgs/Atari_Smoke.yaml --device cuda:0 --no-progress

python Main.py --config Cfgs/MiniGrid.yaml --method DQN --device cuda:0
python Main.py --config Cfgs/MiniGrid.yaml --method DoubleDQN --device cuda:0
python Main.py --config Cfgs/Atari.yaml --method DoubleDQN --device cuda:0
```

训练输出位于 `Results/<环境>_<算法>_seed.../`，包含解析后的 `config.json`、本地 `metrics.jsonl`、按原始评估回报选择的 `best_raw_return.pt` 和 `final.pt`。离线 SwanLab 数据位于 `swanlog/`，登录后可用 `swanlab sync <run目录>` 上传。`import_swanlab.py --config Cfgs/MiniGrid.yaml --dry-run` 可检查待上传目录；该工具会扫描历史日志，正式上传前应指定需要的 `--log-dir`。

周期评估沿用全局环境步数间隔，但仅在 `learning_starts` 之后且至少完成一次 Q 更新才触发。默认 Atari 热身 80,000 步、评估间隔 25,000 步，因此首次周期评估为 100,000 步；训练结束时始终保留最终评估，包括仅运行热身的短测。评估阶段会显示局数、步数及定期状态输出。

### SwanLab 上传警告与 MultiRoom 零奖励

`transport.worker:warn` 只表示后台上传失败。当前网络曾复现对象文件上传的
`SSLError`，随后 SDK 自动重试成功；访问 API 成功并不保证对象文件上传连接稳定。
Recorder 现在默认每 5 秒批量发送最多 512 条记录，仅采集 stdout 控制台日志，
避免把 stderr 进度条反复上传；SDK 的初始化网络错误使用 offline 降级策略。
网络问题不应通过关闭 TLS 校验解决。`metrics.jsonl` 始终先落盘，SDK 同步日志调用
发生网络异常时训练继续；`swanlab_status.json` 每约 30 秒记录待上传条数、失败类型和
主机名，不写 API Key 或对象存储签名链接。训练中的异步上传错误仍由 SDK 重试，
这些措施不能保证外部网络不再断连。

需要完全离线运行时，可覆盖配置而不丢弃实验记录：

```bash
python Main.py --config Cfgs/MultiRoom.yaml --device cuda:0 --swanlab-mode offline
# 网络恢复后执行 SDK 提示的 swanlab sync <run目录>
```

MultiRoom 只有成功到达终点才有正奖励。标准 N6 默认 120 步超时，随机探索可能一直
没有成功轨迹。全零外部奖励下，均匀 Beta 先验没有状态间的定向探索信息；仅靠这项
图塑形机制不能保证发现第一条成功轨迹。不能通过强制拟合随机 bootstrap 值来冒充
有效的 Beta 学习。课程学习或额外内在探索属于额外实验设计，目前不自动启用。

冷启动门槛已从“本次采样块有奖励”修正为“整个采集过程曾见到非零奖励”，避免漏掉
稀有成功。`train/nonzero_rewards_seen` 记录累计发现次数，
`system/replay_nonzero_rewards` 记录仍在回放中的非零奖励数，
`beta/waiting_for_reward` 表示正在等待首个真实信号。`beta/skip_reason_code` 的含义：

| 代码 | 含义 |
|---|---|
| 0 | Beta 已更新 |
| 1 | 尚未到 Beta 更新间隔 |
| 2 | 尚未收集到非零环境奖励 |
| 3 | 标签分位数区间不足或标签无效 |
| 4 | 尚无有效连续回放块 |

`train/episode_terminated` / `train/episode_truncated` 可区分真正终止与超时。
若显式设置 `env_cfg.max_episode_steps`，现在也同步设置 MiniGrid 内部 `max_steps`，
避免只增加外层 TimeLimit 却仍在内部默认时限结束。增加时限会改变任务和奖励计算，
与标准时限实验需要分开比较。运行中的进程不会热加载上述修改。

评估已保存的模型：

```bash
python Main.py --config Cfgs/MiniGrid_Smoke.yaml --device cuda:0 \
  --eval-only --checkpoint Results/<run>/final.pt
```

评估需提供相同的环境和模型配置，基线还需同一个 `--method`。检查点包含优化器、目标网络、归一化统计和模型参数，不包含回放池或完整环境/RNG 状态；目前 CLI 支持训练和独立评估，不提供精确断点续训。

## 实现结构与更新流程

```text
Main.py / Run_GPU.py   参数、配置与 GPU 入口
Benchmark.py           多算法、多配置、多种子顺序实验
Cfgs/                  MiniGrid、MultiRoom、Atari、基线与短运行配置
Algos/DQN.py           单头 DQN / Double DQN，双头 Q 更新公共逻辑
Algos/UGRDQN.py        在线多步标签、EMA 分位数、Beta NLL/KL、动态塑形
Algos/Graph.py         双向时序边、对称 k-NN 高斯核、置信重加权
Mods/QNetworks.py     MiniGrid 小卷积 / Atari Nature CNN，原始与塑形 Q 头
Mods/Potentials.py    64 -> 32 对称归一化 GCN 与双 Beta 参数头
Data/                  uint8 环形回放与 L+1 节点/转移对齐
Envs/                  图像转换、Atari 预处理、在线帧堆叠
Utils/                 配置继承、训练管理、评估与 SwanLab 记录
Test/                  数值、边界、梯度和真实环境集成测试
```

1. 环境交互使用混合 Q 的 epsilon-greedy；写入原始训练奖励、真实终止/超时、写入步数和所选动作的完整行为概率。原始训练奖励在 Atari 中指裁剪后的外部奖励，日志与评估仍使用未裁剪游戏得分。回放池始终不保存塑形奖励。
2. UGR 从同一回放池采样 `K` 个连续 `L` 转移块，每块产生 `L+1` 个节点，显式记录 `sources/targets`。末端允许真正终止或超时，块内部绝不跨 reset 或环形写指针。节点的 n-step 标签可使用块外已收集的后续转移，在终止/超时/最新数据处截断。
3. 无梯度提取 Target Q 的倒数第二层特征并作 L2 归一化。局部真实边双向化；跨块桥接使用 `P + eta * sqrt(w_i*w_j) * symmetric_knn * Gaussian`，然后加自环并作 `D^-1/2 A D^-1/2` 归一化。
4. 每隔指定 Q 更新次数，用原始 Q 的在线 n-step Double-DQN bootstrap 构造 Beta 标签，更新 EMA 分位数。全零奖励冷启动或分位数区间不足时跳过 Beta 更新；冷启动塑形使用精确 `Beta(1,1)` 先验。
5. Beta 网络输出 `softplus(logit)+1` 的参数，优化内部截断标签上的 NLL 加 `KL(Beta || Uniform)`。GCN 输入、邻接和监督目标均断梯度。
6. Target Beta 在同一张图上仅前向一次；每个节点只生成一次势能，供相邻转移复用。`r_shape = r + scale * [gamma*(1-terminated)*Phi(next)-Phi(current)]`，默认乐观均值加标准差，也支持截断 Thompson 采样和纯均值。
7. 原始头仅使用原始奖励，塑形头使用动态重标奖励，两者各自使用 Double-DQN 选动作/估值和 Huber 损失。裁剪联合 Q 梯度；塑形头进入编码器的梯度默认乘 0.5。Q 更新后按 Polyak 更新 Target Beta；Target Q 按环境步数定期硬/软更新。行为和评估均无需 GCN。

DQN/DoubleDQN 基线为单头网络，独立均匀采样一步转移，不构图、不实例化 Beta 网络。两者区别仅是 DQN 用目标网络取最大值，而 DoubleDQN 用在线网络选动作、目标网络估值。

## 理论边界

以下区别必须保留，避免把可检验的算法假设写成已成立的定理：

- **动态 PBRS**：[Devlin & Kudenko (2012), Eq. 4](https://www.ifaamas.org/Proceedings/aamas2012/papers/2C_3.pdf) 使用 `gamma*Phi(s',t')-Phi(s,t)`。当前方案的“同一训练快照重标 replay + Polyak”并不自动满足该时刻一致条件。固定、状态唯一的势能可使用通常的望远镜求和论证；图条件势能还随采样邻域变化，同一状态的不同图出现、不同采样之间也不保证相同势能。这里实现的是图条件 replay 塑形研究算法，不能据此宣称严格策略不变或非线性 DQN 收敛。
- **多步 off-policy**：未对中间行为动作校正的 n-step return 不严格无偏；图边的 freshness/截断重要性权重也不构成完整的轨迹分布校正。原始 Q 头始终一步更新；Beta 标签默认 `n_step=3`，可设为 `1` 做消融。Double DQN 减轻最大化偏差，不保证任意函数近似下完全无偏。
- **共享编码器**：原始头的奖励目标与塑形分离，但塑形损失仍可通过共享编码器影响原始 Q。`shaped_gradient_scale=0` 可阻断此路径，`0.5` 是默认折中。
- **概率解释**：未正则化的分布对数评分是真评分规则，但有限参数 Beta 拟合、额外 KL、变化的监督标签和图邻域并不保证严格校准，更不等价于已证明的贝叶斯后验。`softplus+1` 保证内部单峰，不能在有限 logits 下精确达到均匀先验，故冷启动显式使用 `Beta(1,1)`。乐观势能 `mean+c*std` 也不一定在 `[0,1]`。
- **超时**：真正终止只屏蔽下一状态势能和 bootstrap；外部 time-limit 使用实际最终画面 bootstrap，并阻止跨回合取多步奖励。若任务本身是有限时域 MDP，剩余时间应进入状态并把任务结束建模为 terminal，不能把这两种语义混用。

## 环境、内存和可比性

MiniGrid 使用 `ImgObsWrapper`、CHW uint8 符号网格，在 GPU 上除以 10；三层 `kernel=2, stride=1` 卷积的通道为 16/32/64，最后映射到 128 维。默认部分观测不是完整 Markov 状态，本项目未额外引入递归记忆或任务 mission 编码。

Atari 使用 ALE v5 的显式 `frameskip=1`，外层 preprocessing 执行 4 次 action repeat、最后两帧 max pooling、84x84 灰度、最多 30 次随机 no-op 和必要的 FIRE 启动。训练裁剪奖励、评估使用原始得分；默认不使用 life-loss 伪终止，sticky-action 概率明确设为 0，和使用 episodic-life 或 sticky actions 的其他基线结果需分开比较。

回放池仅存单张 `uint8` 灰度帧，采样/交互时按相同规则补零构造 4 帧堆叠，入网后除以 255。100 万张 84x84 帧约 7.06 GB 十进制（6.57 GiB），另有元数据、每回合最终帧的边界例外和临时采样张量；不是完整 float32 FrameStack 的百 GB 存储。历史帧被覆盖的样本会排除，而非伪造历史。

`total_env_steps` 计预处理后 agent decisions。Atari 默认 250 万决策约对应 1000 万原始游戏帧，未计 reset/no-op/FIRE；`max_episode_steps=108000` 则由 ALE 内层按原始帧计时。图规模是 `K*(L+1)`：MiniGrid 16*(16+1)=272，Atari 8*(32+1)=264；每次 Q 更新使用 256 条转移。基线也用 256 条，方便内部匹配；这不同于常见 Atari DQN 的 batch size 32。精确 k-NN 为 `O(N^2*d)`，这里只对小批次图计算，不对整个 replay 建图。

## 实验与消融

```bash
# 六组 GPU 短运行：两个环境 x 三种方法，默认离线 SwanLab
python Benchmark.py

# 正式实验：相同环境、预算、评估设置下比较多个种子
python Benchmark.py --configs Cfgs/MiniGrid.yaml Cfgs/MultiRoom.yaml Cfgs/Atari.yaml \
  --methods DQN DoubleDQN UGR-DQN --seeds 0 1 2 3 4 --device cuda:0
```

每组保留独立模型/指标，汇总清单位于 `Results/benchmark-*/manifest.json`，含命令、退出码、最终指标及输出位置。用多种子成功率、原始回报曲线、达到阈值的交互数和运行耗时评价效果；短运行仅说明程序链路可执行，不说明优于基线或已经解决稀疏探索。正式运行的工作量很大，短运行验证不会自动启动完整预算实验。

YAML 可通过 `base: MiniGrid.yaml` / `base: Atari.yaml` 继承并覆盖字段：

| 目的 | 配置 |
|---|---|
| 新鲜度 / 重要性 / 二者结合 / 无重权 | `alg_cfg.graph.weight_mode: freshness / importance / both / none` |
| 禁用相似度桥接 | `alg_cfg.graph.similarity_edges: false` |
| 禁用时序边 | `alg_cfg.graph.temporal_edges: false` |
| 仅跨真实 episode 连边 | `alg_cfg.graph.cross_episode_only: true` |
| 乐观 / Thompson / 均值势能 | `alg_cfg.potential_mode: optimistic / thompson / mean` 或 `--potential-mode` |
| 一步监督标签 | `alg_cfg.n_step: 1` |
| 限制辅助编码器梯度 | `alg_cfg.shaped_gradient_scale: 0 / 0.5 / 1` |
| 不塑形但保留双头 | `alg_cfg.shaping_scale: 0` |

## 测试与参考

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s Test -p '*_Test.py' -v
python -m pip check
```

测试覆盖 L+1 索引、原始奖励保持不变、环形覆盖、reset 与 timeout、已知多步回报、DQN/DoubleDQN 数值区别、Beta NLL/KL 公式、全零冷启动、图对称性、梯度隔离、软/硬目标更新、行为概率、检查点重载和真实 MiniGrid 管理流程。

本机验证：20 项测试全部通过，`pip check` 无冲突；MiniGrid-Empty 与 Atari Breakout 的三个方法共六组 GPU 短运行全部结束，UGR 分别执行了 50 和 26 次 Beta 更新。另验证了 DoorKey、MultiRoom 的零奖励冷启动，以及 Thompson + freshness/importance 联合权重分支。独立 GPU 命令可重载 Atari 检查点并完成评估。上述短运行的最终评估回报均为 0，不能作为算法有效性或优越性的证据。当前会话的具体配置、版本、模型位置和指标保存在 `Results/ugrdqn-validation.json`，测试日志在 `Results/ugrdqn-tests.log`。

基线实现参考 [CleanRL DQN Atari](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn_atari.py) 的图像编码与 epsilon-greedy/target-network 结构、[Stable-Baselines3 DQN](https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/dqn/dqn.py) 的 Huber/梯度裁剪模式；使用本仓库风格重新组织实现，没有将这些仓库作为运行依赖。Double DQN 的动作选择和目标估值依据 [van Hasselt et al.](https://arxiv.org/abs/1509.06461)。环境接口依据 [MiniGrid](https://minigrid.farama.org/)、[ALE](https://ale.farama.org/) 和 [Gymnasium AtariPreprocessing](https://gymnasium.farama.org/api/wrappers/misc_wrappers/#gymnasium.wrappers.AtariPreprocessing)。
