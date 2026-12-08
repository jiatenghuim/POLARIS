# Off-Policy UGR-DQN 正式实验与自上而下消融操作手册

> 本文档定位为**本地实验运行与消融实操手册**（优先保证详细、可直接复制替换运行、少踩坑）。
> 已包含本次代码审计修复后的最新配置、稀疏环境优先级推荐表、完整版主实验命令、自上而下消融矩阵与监控排查指南。

---

## 一、 本次已修复的代码与配置问题（运行前先了解改动）

1. **短回合不再被丢弃（[Data/Buffers.py](Data/Buffers.py)）**：允许 chunk 跨 episode 采样，在回合边界（`terminated` / `truncated`）处自动插入独立后继节点并切断跨回合时序边。像 `MiniGrid-Empty`、`DoorKey-6x6`、`DoorKey-8x8` 后期学会的 10–15 步最优成功轨迹不再被 `_valid_start` 拒采。
2. **终止吸收态不再污染 GCN（[Data/Types.py](Data/Types.py)、[Data/Buffers.py](Data/Buffers.py)、[Algos/Graph.py](Algos/Graph.py)）**：真正终止的后继节点 `s_T` 标记为 `terminal_nodes=True`、`label_mask=False`，不再给 `s_T` 强行喂 `0.0` 监督标签，也不再向 `s_{T-1}` 或跨 chunk k-NN 连边，消除终点附近的标签冲突；超时（`truncated=True, terminated=False`）节点仍正常连图和 bootstrap。
3. **稀疏奖励分位数归一化防截断（[Cfgs/MiniGrid.yaml](Cfgs/MiniGrid.yaml)）**：`return_normalizer` 从 `0.05/0.95`、`min_range=1e-6` 调整为 `lower_quantile: 0.01`、`upper_quantile: 1.0`、`min_range: 0.01`，避免 `<5%` 稀有正奖励被 95% 分位数切掉，也避免随机初始化的 Q 噪声触发虚假 Beta 更新。
4. **重要性权重温度修正（[Cfgs/MiniGrid.yaml](Cfgs/MiniGrid.yaml)）**：`graph.temperature` 从 `1.0` 调整为 `0.1`，修复 MiniGrid（$Q \in [0, 1]$）跑 `weight_mode=importance/both` 消融时权重倒挂的问题。
5. **Atari 基线与评估对齐（[Cfgs/Atari.yaml](Cfgs/Atari.yaml)、[Utils/Admin.py](Utils/Admin.py)、[Envs/Wrappers.py](Envs/Wrappers.py)）**：
   - `total_env_steps=2,500,000`（约 1000 万原始帧）下，`exploration_steps` 从 `1,000,000` 调整为 `250,000`（前 10% = 100 万原始帧线性退火，对齐 Nature DQN 与 CleanRL/SB3 比例），`learning_starts` 从 `80,000` 调整为 `20,000`（8 万原始帧），避免基线在 2.5M 步内过慢。
   - 新增 `exp_cfg.evaluation.eval_epsilon`：MiniGrid 默认 `0.0`（纯贪心）；Atari 默认 `0.001`（防止 Breakout 等游戏掉命后确定性死循环不按 FIRE）。
6. **采样与前向提速（[Data/Buffers.py](Data/Buffers.py)、[Algos/UGRDQN.py](Algos/UGRDQN.py)）**：`_return_target` 不再在 `n_step` 循环内重复构造帧堆叠；`weight_mode=freshness` 时跳过无用的 `q_network(batch.observations)` 前向。
7. **命令行消融直通参数（[Main.py](Main.py)、[Utils/Admin.py](Utils/Admin.py)）**：无需改 YAML，直接通过 CLI 覆盖 `--weight-mode`、`--no-similarity-edges`、`--no-temporal-edges`、`--potential-mode`、`--shaping-scale`、`--optimism`、`--mixing-lambda`、`--n-step`、`--shaped-gradient-scale`、`--eval-epsilon`、`--run-tag`。

---

## 二、 应该优先跑哪些环境？（MiniGrid & Atari 稀疏度分级推荐表）

> **选环境核心原则**：
> 我们的算法属于**先验无关的图传播 + 不确定性奖励塑形**，它解决的核心痛点是**“一旦收集到少量正奖励或稀疏/延迟反馈，如何把奖励信号跨轨迹、高效地传播到前期状态并引导探索”**。
> - **太稠密**（如 `Pong`、`SpaceInvaders`）：原奖励每几步就有反馈，塑形收益很小（原论文 `UGR.pdf` Table IV 也明确显示 Pong/SpaceInvaders 上 UGR 没有优势），只适合拿来做**基线健康度校验**。
> - **极度稀疏到随机探索 50 万步都碰不到 1 次正奖励**（如 `MultiRoom-N6`、`PrivateEye`、`Montezuma`）：因为我们不做额外内在好奇心（RND/ICM），在 `train/nonzero_rewards_seen == 0` 之前 Beta 始终停在均匀先验，此时 UGR 无法凭空发现第一条成功轨迹。
> - **黄金验证区间（最容易看出 UGR-DQN 吊打 DQN/DoubleDQN）**：**中等偏强稀疏 / 延迟多阶段奖励**——随机探索或早期 Q 学习能偶然碰到少量正奖励，但纯 1-step TD 传播很慢、样本效率低的环境！

### 2.1 MiniGrid 优先运行顺序表（迭代快，强烈建议先跑 MiniGrid 验证算法！）

| 优先级 | 环境 ID（已校验存在） | 稀疏/延迟特征 | 推荐总步数 (`total_env_steps`) | 为什么选它 & 预期现象 |
| :---: | :--- | :--- | :---: | :--- |
| **P0（基线校验）** | `MiniGrid-Empty-8x8-v0` | 轻度稀疏（仅终点给 `0~1`） | `100,000` | **先确认基线没写坏**：DQN / DoubleDQN 应在 3–6 万步内收敛到成功率 `>0.95`。不指望在这里拉开巨大差距，只验证代码和基线可信。 |
| **P1（首选出差异）** | `MiniGrid-DoorKey-6x6-v0` | **中强稀疏 + 多阶段**（拿钥匙 → 开门 → 到终点，只有终点给奖励） | `300,000 ~ 500,000` | **第一首选！** 6x6 尺寸下随机探索能在早期偶尔碰出正奖励，但纯 DQN 信用分配极慢；UGR 的跨轨迹图传播 + 乐观势能最容易在这里拉开样本效率差距。 |
| **P1（首选出差异）** | `MiniGrid-MultiRoom-N2-S4-v0` | **中强稀疏 + 房间导航**（两房间开门穿行，仅终点给奖励） | `300,000 ~ 500,000` | 比 N4/N6 容易碰到首个正奖励，同时具备跨房间门廊瓶颈，适合验证跨轨迹 k-NN 桥接价值。 |
| **P1（首选出差异）** | `MiniGrid-Unlock-v0` | **中度稀疏 + 子目标依赖**（找钥匙开锁即通关） | `300,000` | 比 DoorKey 少一步走终点，更容易触发冷启动，适合快速验证 UGR 加速收敛。 |
| **P2（进阶验证）** | `MiniGrid-FourRooms-v0` | **强稀疏 + 长路径多瓶颈**（四房间随机起点与目标） | `500,000 ~ 1,000,000` | 空间结构对称且局部视野重复度高，非常考验图特征跨轨迹泛化能力。 |
| **P2（高难稀疏）** | `MiniGrid-DoorKey-8x8-v0` | **强稀疏**（8x8 地图，最大 640 步） | `1,000,000` | 难度明显高于 6x6；前期可能需要较久才能见到首个正奖励，建议先在 6x6 跑出明显优势后再上 8x8。 |
| **P3（极难慎先跑）** | `MiniGrid-MultiRoom-N4-S5-v1` / `N6-v0` | **极度稀疏**（四/六房间连续开门，N4 默认 80 步、N6 默认 120 步） | `1,000,000+` | 纯 $\epsilon$-greedy 经常全程 0 奖励，容易导致三个方法全是 0 看不出区别，**不要拿它当第一个验证环境**。 |

### 2.2 Atari 优先运行顺序表（结合原论文 `UGR.pdf` Table IV 实测提升与稀疏特性）

> 注：Atari 下 **1 个 `env_step` ≈ 4 帧原始游戏帧**；`2,500,000` 步 ≈ **10M 原始帧**（与原论文 `UGR.pdf` Atari 实验的 10M frames 预算对齐！）。

| 优先级 | 环境 ID（已校验存在） | 稀疏/延迟特征 | 原论文 `UGR.pdf` 表现 | 推荐总步数（约折合帧数） | 为什么选它 |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **P0（基线校验）** | `ALE/Pong-v5` | 稠密即时奖励 | 负/持平（15.07 vs 16.16） | `1,000,000`（4M 帧） | **只用于校验 DQN/DoubleDQN 基线是否可信**：正确基线在 1M 步内应打到 `+15 ~ +20`。不要用 Pong 证明 UGR 强。 |
| **P0（基线校验）** | `ALE/Breakout-v5` | 中等偏稠密 | 小幅提升（+12%） | `2,500,000`（10M 帧） | 经典 Atari DQN 标尺；同时检验掉命后 `eval_epsilon=0.001` 是否避免评估卡死。 |
| **P1（最优先对比）** | `ALE/Freeway-v5` | **典型稀疏奖励**（安全穿过 10 条车道才给 `+1`） | 胜出（33.26 vs 31.39） | `2,500,000`（10M 帧） | **Atari 第一首选！** 动作少（3 个动作）、随机探索就能偶发拿到 +1 避开纯冷启动死锁，且稀疏特性极强，DQN 极慢，最容易快速看出图塑形收益！ |
| **P1（最优先对比）** | `ALE/Kangaroo-v5` | **多阶段延迟稀疏**（躲障碍爬三层梯子救小袋鼠） | **暴涨 +72%**（14020 vs 8138） | `2,500,000`（10M 帧） | 原论文 Atari 提升最惊人的环境之一，长时域导航结构极其契合图势能传播。 |
| **P1（最优先对比）** | `ALE/Qbert-v5` | **结构化稀疏 + 探索**（跳遍金字塔方块防掉落） | **暴涨 +54%**（13853 vs 8968） | `2,500,000`（10M 帧） | 原论文核心代表环境，空间状态相似性强，跨轨迹 k-NN 收益大。 |
| **P1（最优先对比）** | `ALE/Seaquest-v5` | **长时域延迟奖励**（救潜水员并上浮换气才能结算高分） | **大涨 +34%**（1755 vs 1310） | `2,500,000`（10M 帧） | 经典延迟信用分配基准，原论文优势显著，适合对比 DoubleDQN vs UGR-DQN。 |
| **P2（进阶扩展）** | `ALE/Frostbite-v5` | **强稀疏延迟**（跳浮冰造完冰屋再进屋才得高分） | 胜出（325 vs 296） | `2,500,000`（10M 帧） | 经典稀疏探索 Atari，能补充强稀疏说服力。 |
| **P2（进阶扩展）** | `ALE/BankHeist-v5` | **迷宫导航 + 稀疏得分** | 胜出（+15%） | `2,500,000`（10M 帧） | 迷宫结构适合图卷积传播状态势能。 |
| **P2（进阶扩展）** | `ALE/Gopher-v5` | 延迟防守得分 | **暴涨 +95%**（1974 vs 1010） | `2,500,000`（10M 帧） | 原论文提升幅度最高的环境，可作为高收益展示项。 |
| **P3（极难/慎用）** | `ALE/PrivateEye-v5` | 极度稀疏探索 | 胜出（108 vs 94） | `2,500,000+` | 探索极难、方差大，适合后期补强，不适合第一轮排错。 |
| **避坑（不优先）** | `SpaceInvaders` / `AirRaid` / `UpNDown` / `Krull` / `Hero` | 太稠密或画面非平稳多阶段 | 原论文明确记录的 6 个非优势游戏 | — | 除非后期做完整 30 游戏大表，否则不要拿它们当主力验证环境。 |

---

## 三、 完整实验与“自上而下”消融运行指令（可直接复制替换变量）

### 3.0 准备环境与快速单元测试

Linux / 服务器（推荐在你的 `durnd` 环境下）：
```bash
conda activate durnd
# 如首次配置依赖：
# python -m pip install -r requirements.txt
# python -m pip install --upgrade swanlab

# 运行全部单元测试（验证本次修改无误，应全部 OK）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s Test -p '*_Test.py' -v
```

如果网络不稳定，把下面命令中的 `SWANLAB_MODE="online"` 改成 `SWANLAB_MODE="offline"`（训练完后执行 `swanlab sync swanlog/<run目录>` 补传），或者加 `--no-swanlab` 只写本地 `metrics.jsonl`。

---

### 3.1 第一阶段：先跑完整版主实验（UGR-DQN vs DoubleDQN vs DQN）

> **策略**：先选 **1–2 个 P1 黄金环境**（如 MiniGrid 选 `MiniGrid-DoorKey-6x6-v0`，Atari 选 `ALE/Freeway-v5` 和 `ALE/Kangaroo-v5`），先跑 **3 个种子**（`0 1 2`），确认：
> 1. `DoubleDQN` / `DQN` 曲线正常上升（基线可信）；
> 2. 完整版 `UGR-DQN` 曲线在样本效率或最终分数上明显优于 `DoubleDQN`！

#### A. MiniGrid 主实验（Linux / Bash，直接改顶部变量即可）

```bash
# ===== 可直接替换的参数 =====
ENV_ID="MiniGrid-DoorKey-6x6-v0"   # P0: MiniGrid-Empty-8x8-v0 | P1: MiniGrid-DoorKey-6x6-v0 / MiniGrid-MultiRoom-N2-S4-v0 / MiniGrid-Unlock-v0
STEPS=400000                        # Empty-8x8 用 100000；DoorKey-6x6 / MultiRoom-N2-S4 用 300000~500000；DoorKey-8x8 用 1000000
GPU="cuda:0"
SWANLAB_MODE="online"               # 网络波动时改为 offline
SEEDS=(0 1 2)
# ===========================

for SEED in "${SEEDS[@]}"; do
  for METHOD in DoubleDQN UGR-DQN DQN; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SWANLAB_MODE=$SWANLAB_MODE \
      python Main.py \
      --config Cfgs/MiniGrid.yaml \
      --env-id "$ENV_ID" \
      --method "$METHOD" \
      --seed "$SEED" \
      --total-env-steps "$STEPS" \
      --device "$GPU" \
      --run-tag main
  done
done
```

> **Windows PowerShell 版本（按需使用）**：
```powershell
$ENV_ID = "MiniGrid-DoorKey-6x6-v0"
$STEPS = 400000
$GPU = "cuda:0"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:SWANLAB_MODE = "online"

foreach ($SEED in @(0, 1, 2)) {
  foreach ($METHOD in @("DoubleDQN", "UGR-DQN", "DQN")) {
    python Main.py --config Cfgs/MiniGrid.yaml --env-id $ENV_ID --method $METHOD --seed $SEED --total-env-steps $STEPS --device $GPU --run-tag main
  }
}
```

#### B. Atari 主实验（Linux / Bash，直接改顶部变量即可）

```bash
# ===== 可直接替换的参数 =====
ENV_ID="ALE/Freeway-v5"            # P0: ALE/Pong-v5 / ALE/Breakout-v5 | P1: ALE/Freeway-v5 / ALE/Kangaroo-v5 / ALE/Qbert-v5 / ALE/Seaquest-v5
STEPS=2500000                      # 2.5M env_steps ≈ 10M 原始帧（Pong 校验可用 1000000）
GPU="cuda:0"
SWANLAB_MODE="online"
SEEDS=(0 1 2)
# ===========================

for SEED in "${SEEDS[@]}"; do
  for METHOD in DoubleDQN UGR-DQN DQN; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SWANLAB_MODE=$SWANLAB_MODE \
      python Main.py \
      --config Cfgs/Atari.yaml \
      --env-id "$ENV_ID" \
      --method "$METHOD" \
      --seed "$SEED" \
      --total-env-steps "$STEPS" \
      --device "$GPU" \
      --run-tag main
  done
done
```

#### C. 单条命令模板（适合手动把不同 seed/方法分到不同 GPU 跑）

```bash
# 直接替换 $CFG / $ENV_ID / $METHOD / $SEED / $STEPS / $GPU / $TAG
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SWANLAB_MODE=online \
  python Main.py \
  --config "$CFG" \
  --env-id "$ENV_ID" \
  --method "$METHOD" \
  --seed "$SEED" \
  --total-env-steps "$STEPS" \
  --device "$GPU" \
  --run-tag "$TAG"
```

---

### 3.2 第二阶段：自上而下（Top-Down）消融实验矩阵

一旦完整版 `UGR-DQN` 在某个 P1 环境上明显跑赢 `DoubleDQN`，立刻在该环境上固定相同 `SEEDS=(0 1 2)` 做**自上而下逐项剥离消融**（每次只去掉一个核心组件，最快定位“到底是哪部分带来了增益”）：

| 消融编号 | `--run-tag` 名称 | 额外 CLI 参数（相对完整版 `UGR-DQN`） | 验证的核心假设 |
| :---: | :--- | :--- | :--- |
| **Full** | `full` | *(无，默认完整版)* | 基准对照：完整 Off-Policy UGR-DQN（跨轨迹 k-NN + freshness 边权 + n-step Beta NLL + 乐观不确定性势能 + 双头解耦） |
| **A1** | `wo_sim` | `--no-similarity-edges` | **拆掉跨轨迹高斯核 k-NN 桥接边**（只留子轨迹内时序边）。如果明显掉点，证明**跨轨迹图传播**是核心增益。 |
| **A2** | `wo_optimism` | `--potential-mode mean` | **拆掉 Beta 不确定性乐观探索项**（$c\sqrt{\text{Var}} \to 0$，只用均值势能 $\bar{\Phi}$）。如果掉点，证明**不确定性引导探索**在起作用。 |
| **A2-TS** | `thompson` | `--potential-mode thompson` | 对比原论文的 **Thompson 采样势能** vs 我们的**低方差闭式乐观势能**（观察方差与稳定性差异）。 |
| **A3** | `wo_freshness` | `--weight-mode none` | **拆掉 Off-policy 边权新鲜度衰减**。如果后期变差或波动变大，证明**Off-policy 分布偏移边权修正**有效。 |
| **A3-Imp** | `imp` / `both` | `--weight-mode importance` 或 `--weight-mode both` | 对比**截断重要性采样权重** / **联合权重** vs 纯 freshness（已校准 `temperature=0.1`）。 |
| **A4** | `nstep1` | `--n-step 1` | **拆掉在线 $n$-step（退化为 1-step Double-DQN 标签）**。如果前期启动变慢，证明 **$n$-step 稀疏穿透**有效。 |
| **A5** | `wo_shaping` | `--shaping-scale 0.0` | **关闭塑形奖励，只留双头结构和 chunk 采样**。**最关键对照！** 用于排除“增益仅仅来自双头集成或 chunk 采样本身”的假象。 |
| **A6（选跑）** | `wo_temp` | `--no-temporal-edges` | 拆掉子轨迹内部时序边（只留相似度边），验证**轨迹块时序连通性**的必要性。 |
| **A7（诊断）** | `grad0` | `--shaped-gradient-scale 0.0` | 完全阻断塑形头对共享 CNN 的梯度。仅在发现 `UGR-DQN` 反而比 `DoubleDQN` 差时跑，用于排查 CNN 表征是否被带偏。 |

#### 一键自上而下消融脚本（Linux / Bash，直接改顶部 4 行）

```bash
# ===== 替换成你第一阶段跑出明显优势的环境与配置 =====
CFG="Cfgs/MiniGrid.yaml"           # Atari 改为 Cfgs/Atari.yaml
ENV_ID="MiniGrid-DoorKey-6x6-v0"   # Atari 改为 ALE/Freeway-v5 或 ALE/Kangaroo-v5
STEPS=400000                       # Atari 改为 2500000
GPU="cuda:0"
SWANLAB_MODE="online"
SEEDS=(0 1 2)
# =================================================

run_ablation() {
  local TAG="$1"; shift
  for SEED in "${SEEDS[@]}"; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SWANLAB_MODE=$SWANLAB_MODE \
      python Main.py \
      --config "$CFG" \
      --env-id "$ENV_ID" \
      --method UGR-DQN \
      --seed "$SEED" \
      --total-env-steps "$STEPS" \
      --device "$GPU" \
      --run-tag "$TAG" \
      "$@"
  done
}

# 核心 5 组（最优先跑，最快回答“哪部分起作用”）
run_ablation "wo_shaping"   --shaping-scale 0.0
run_ablation "wo_sim"       --no-similarity-edges
run_ablation "wo_optimism"  --potential-mode mean
run_ablation "wo_freshness" --weight-mode none
run_ablation "nstep1"       --n-step 1

# 进阶对比 3 组（核心 5 组看完后再补）
run_ablation "thompson"     --potential-mode thompson
run_ablation "both_weight"  --weight-mode both
run_ablation "wo_temp"      --no-temporal-edges
```

#### 快速读图诊断决策树（看消融曲线怎么判断）
- **情况 1：`full > DoubleDQN` 且 `wo_shaping ≈ DoubleDQN`** → 恭喜！增益确实来自 UGR 塑形机制而非双头结构。继续看 `wo_sim`、`wo_optimism`、`wo_freshness`、`nstep1` 谁掉得最狠，掉得最狠的就是最核心贡献模块。
- **情况 2：`wo_shaping` 就已经明显高于 `DoubleDQN`** → 说明增益有相当一部分来自 chunk 采样或双头正则化，论文中必须把 `wo_shaping` 作为强消融基线，且重点观察 `full` 相对 `wo_shaping` 的净提升。
- **情况 3：`full` 不如 `DoubleDQN`（或前期震荡严重）** → 按以下顺序排错：
  1. 查 `beta/updates` 和 `beta/skip_reason_code`：如果 `beta/updates` 一直是 0，说明一直卡在冷启动（`code=2` 没见过正奖励，换更易冷启动的 P1 环境；`code=3` 分位数范围不足）。
  2. 查 `train/shaping_term_std` 与 `train/raw_reward_mean`：如果 `shaping_scale * shaping_term_std` 明显盖过了真实奖励量级，把 `--shaping-scale` 减半（例如 MiniGrid `0.1 -> 0.05`，Atari `0.05 -> 0.02`）或提高 `--mixing-lambda`（例如 `0.6 -> 0.8`）。
  3. 跑一组 `--shaped-gradient-scale 0.0 --run-tag grad0`：如果 `grad0` 明显变好，说明早期塑形头梯度把共享 CNN 表征带偏了。
  4. 跑一组 `--potential-mode mean --run-tag wo_optimism`：如果 `mean` 比 `optimistic` 明显稳且分高，说明 `optimism=1.0` 偏大，尝试 `--optimism 0.25` 或 `0.5`。

---

## 四、 正式实验必须注意的问题（避坑清单）

### 4.1 步数与帧数换算（写实验记录和论文表格千万别混）
- **MiniGrid**：`1 env_step = 1 帧`。
- **Atari**：底层 `frameskip=1` + 外层 `AtariPreprocessing(frame_skip=4)`，**`1 env_step ≈ 4 原始游戏帧`**。
  - `2,500,000 env_steps` ≈ **10M 原始帧**（与原论文 `UGR.pdf` 的 10M frames 设定对齐）。
  - `max_episode_steps: 108000` 限制的是 **108,000 原始帧**（≈ 27,000 `env_steps`）。
  - 每次 `reset()` 中的随机 `noop_max=30` 与 `FireResetWrapper` 不计入 `env_step`。

### 4.2 严格公平对比规则
1. **同环境同种子同预算**：对比 `DQN`、`DoubleDQN`、`UGR-DQN` 和各消融时，确保 `--config`、`--env-id`、`--seed`、`--total-env-steps` 完全一致。
2. **不要跨超参混比**：
   - 修改 `max_episode_steps` 会改变 MiniGrid 内部 `max_steps`（影响奖励公式 `1 - 0.9 * step / max_steps`），改了时限的实验必须单独成组对比。
   - 当前 Atari 配置 `terminal_on_life_loss=False`、`sticky_action_probability=0.0`、`batch_size=256`，内部三方法完全对齐；如果和外部论文（如 CleanRL 开启 `EpisodicLifeEnv` + `batch_size=32` + 40M frames）对照，需在文字中明确注明协议差异。
3. **主评价指标永远看 `evaluation/*`**：
   - 训练期的 `train/raw_episodic_return` 带有 $\epsilon$-greedy 探索噪声，**只能参考**；
   - 论文主曲线和对比表务必以 **`evaluation/raw_return_mean`**（Atari / MiniGrid）和 **`evaluation/success_rate`**（MiniGrid）为准。
   - MiniGrid 评估 `eval_epsilon=0.0`（纯贪心确定性）；Atari 评估 `eval_epsilon=0.001`（99.9% 贪心，仅用于防止掉命后不按 FIRE 死循环）。评估全程不建图、不运行 BetaUGR、不裁剪奖励。

### 4.3 训练中盯紧哪些监控指标（SwanLab / `metrics.jsonl`）

| 指标名 | 正常健康范围 / 预期走势 | 异常信号与含义 |
| :--- | :--- | :--- |
| `evaluation/raw_return_mean` | 随步数稳步上升 | 核心胜负指标（未裁剪原始得分） |
| `evaluation/success_rate` | MiniGrid 趋近 `1.0` | 长期为 0 说明未突破探索瓶颈或评估卡死 |
| `train/nonzero_rewards_seen` | 尽早从 `0` 变正并持续增长 | 长期为 `0` 说明纯随机探索从未触发过奖励，Beta 不会启动 |
| `beta/skip_reason_code` | 冷启动后应主要在 `0`（更新）与 `1`（非间隔步）间交替 | 长期为 `2` = 从未见过非零奖励；长期为 `3` = 标签分位数极差 `< min_range`；长期为 `4` = 回放不足 |
| `beta/updates` | 随训练线性增长（每 `train_frequency * update_interval = 16` 步 +1） | 一直为 `0` 说明 Beta 根本没参与学习 |
| `beta/mean_concentration` | 从初始 `~2.0` 随训练缓慢增长（代表不确定性逐渐收敛） | 若瞬间飙到几百说明过拟合/KL 过小；若一直卡在 `2.0` 说明没学动 |
| `train/shaping_term_mean` | 始终接近 `0`（因为 PBRS 期望差值近似零均值） | 出现持续较大单边偏移需检查终止掩码或正常化范围 |
| `train/shaping_term_std` | 乘以 `shaping_scale` 后应明显小于或接近真实奖励量级（约 `0.005 ~ 0.05`） | 过大则会淹没真实环境奖励 |
| `train/gradient_norm` | 稳定在 `0.1 ~ 5.0` 之间 | 持续顶着 `10.0` 裁剪上限说明学习率偏高或 TD 震荡 |

### 4.4 内存、显存与多进程并行注意事项（防止 OOM）
- **Atari 内存（RAM）消耗大头在 Replay Buffer**：单个 `replay_capacity=1,000,000` 的 Atari 进程仅帧数组就占 **~7.1 GB RAM**（加上元数据、PyTorch 和缓冲区通常共占 **~8.5–10 GB RAM**）。
  - **切忌在 16GB/32GB 内存机器上同时开 4 个 Atari 进程！** 32GB 内存最多同时跑 2 个 Atari；16GB 内存一次只跑 1 个 Atari。
  - MiniGrid 的 `replay_capacity=100,000`（`3×7×7` uint8）仅占几十 MB RAM，单张 8GB GPU（如 RTX 4060）可轻松同时跑 2–4 个 MiniGrid 进程。
- **务必加 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`**：防止 PyTorch/NumPy 抢满 CPU 线程导致多进程互相卡死变慢。
- **Atari `eval` 耗时提示**：每 25,000 步评 10 局；如果某游戏单局很长，不要误以为卡死（终端每 15 秒会打印一次评估进度）。
- **SwanLab 网络容错**：
  - `metrics.jsonl` 始终先写本地磁盘，即使 SwanLab 出现 `SSLError` 警告训练也不会中断；
  - 若服务器外网不稳，直接用 `SWANLAB_MODE=offline` 跑完再用 `swanlab sync swanlog/<run目录>` 统一上传。
  - 每次运行的完整解析配置保存在 `Results/<run>/config.json`，环境信息保存在 `Results/<run>/environment.json`，按最高原始评估分保存 `best_raw_return.pt` 和 `final.pt`。

### 4.5 单独评估已保存的检查点

```bash
python Main.py \
  --config Cfgs/MiniGrid.yaml \
  --env-id MiniGrid-DoorKey-6x6-v0 \
  --method UGR-DQN \
  --device cuda:0 \
  --eval-only \
  --checkpoint Results/<你的运行目录>/best_raw_return.pt
```

*(注意：评估基线时务必传对应的 `--method DQN` 或 `--method DoubleDQN`，且 `--config` / `--env-id` 必须与训练时一致。)*

---

## 五、 CLI 参数速查与代码结构备忘

### 5.1 `Main.py` 支持的命令行覆盖参数

| 参数 | 说明 |
| :--- | :--- |
| `--config` | YAML 配置文件路径（默认 `Cfgs/MiniGrid.yaml`；Atari 用 `Cfgs/Atari.yaml`） |
| `--method` | `DQN` / `DoubleDQN` / `UGR-DQN` |
| `--env-id` | 环境 ID（覆盖 YAML 中的 `env_cfg.env_id`） |
| `--seed` | 随机种子 |
| `--device` | `cuda:0` / `cpu` / `auto` |
| `--total-env-steps` | 总训练环境步数 |
| `--run-tag` | 自定义实验标签（自动拼入 `Results/` 目录名和 SwanLab 实验名，消融必备） |
| `--potential-mode` | `optimistic`（默认）/ `mean` / `thompson` |
| `--weight-mode` | `freshness`（默认）/ `none` / `importance` / `both` |
| `--no-similarity-edges` | 关闭跨轨迹 k-NN 高斯核边 |
| `--no-temporal-edges` | 关闭子轨迹内时序边 |
| `--shaping-scale` | 塑形势能缩放系数 $\beta_{\text{shape}}$（MiniGrid 默认 `0.1`，Atari 默认 `0.05`） |
| `--optimism` | 乐观探索系数 $c$（默认 `1.0`） |
| `--mixing-lambda` | 混合 Q 权重 $\lambda$（MiniGrid 默认 `0.6`，Atari 默认 `0.9`） |
| `--n-step` | Beta 在线监督目标的多步长度（默认 `3`） |
| `--shaped-gradient-scale` | 塑形头回传到共享 CNN 的梯度缩放（默认 `0.5`，设为 `0.0` 完全隔离） |
| `--eval-epsilon` | 评估阶段探索率（MiniGrid 默认 `0.0`，Atari 默认 `0.001`） |
| `--no-progress` / `--no-swanlab` / `--swanlab-mode` | 关闭进度条 / 关闭 SwanLab / 切换 `online`/`offline` |
| `--eval-only` / `--checkpoint` | 仅评估指定 `.pt` 检查点 |

### 5.2 目录结构与理论边界备忘

```text
Main.py / Run_GPU.py   参数、配置与 GPU 入口
Benchmark.py           多算法、多配置、多种子顺序批跑（生成 manifest.json）
Cfgs/                  MiniGrid / MultiRoom / Atari / 基线与短测配置
Algos/DQN.py           单头 DQN / DoubleDQN 基线与双头公共 Q 更新逻辑
Algos/UGRDQN.py        在线 n-step 标签、EMA 分位数、Beta NLL+KL、动态塑形
Algos/Graph.py         双向时序边、对称 k-NN 高斯核、置信重加权、终止节点隔离
Mods/QNetworks.py      MiniGrid 3 层小核 CNN / Atari NatureCNN 与双头 Q 网络
Mods/Potentials.py     64 -> 32 对称归一化 GCN 与单峰 Beta(softplus+1) 头
Data/                  单帧 uint8 环形回放、跨回合安全 chunk 与懒帧堆叠
Envs/                  MiniGrid 图像封装、AtariPreprocessing、FireReset、RawReward
Utils/                 YAML 继承、训练/评估调度（Administrator）与 SwanLab 记录
Test/                  26 项单元与集成测试（数值、边界、短回合、终止隔离、梯度隔离）
```

**写论文时需保持严谨的理论边界**：
- **动态 PBRS**：图条件势能 $\Phi_{\psi^-}(s \mid \mathcal{G})$ 随采样图邻域与 Polyak 参数变化，属于实验性图条件动态回放塑形，论文中宜表述为受 Dynamic PBRS（Devlin & Kudenko, 2012）与有限时域终止条件（Grześ, 2017）启发的设计，不要声称在非线性 DQN + 动态邻域图下具有严格策略不变性定理保证。
- **多步 Off-policy**：原始 Q 头始终采用 1-step Double-DQN 更新；Beta 标签默认 `n_step=3`（未对中间动作做重要性校正），可通过 `--n-step 1` 消融量化偏差与稀疏传播收益的权衡。
- **概率校准**：Beta NLL 属于真评分规则，配合 KL 正则和 `softplus+1` 单峰约束可有效防止方差坍缩，但非平稳标签和有限参数下不构成严格贝叶斯后验。
